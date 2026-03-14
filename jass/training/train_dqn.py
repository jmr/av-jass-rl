"""
jass/training/train_dqn.py — DQN self-play training loop.

Called by train.py when cfg.agent.type == "dqn".
Do not call this module directly; use:

    python -m jass.training.train configs/dqn_per.yaml
"""

import random
from collections import defaultdict, deque
from datetime import datetime
from pathlib import Path

import mlflow
import torch
from tqdm import tqdm

from jass.agents.dqn import DQNAgent
from jass.buffers import DQNBuffers
from jass.config.base import Config
from jass.constant import Phase
from jass.environment.env import JassEnv, SCHIEBEN


def train(cfg: Config):
    train_cfg = cfg.training
    agent_cfg = cfg.agent

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env = JassEnv()
    buffers = DQNBuffers.default(cfg.replay_buffer)
    agent = DQNAgent(
        agent_cfg=agent_cfg,
        network_cfg=cfg.network,
        buffers=buffers,
        device=device,
    )

    # Optional checkpoint resume
    start_episode = 0
    if train_cfg.checkpoint:
        ckpt = torch.load(train_cfg.checkpoint, map_location=device)
        agent.live_net.load_state_dict(ckpt["live_net"])
        agent.target_net.load_state_dict(ckpt["target_net"])
        agent.optimizer.load_state_dict(ckpt["optimizer"])
        agent._steps_done = ckpt.get("steps_done", 0)
        agent._grad_steps = ckpt.get("grad_steps", 0)
        start_episode = ckpt.get("episode", 0)
        tqdm.write(f"Resumed from {train_cfg.checkpoint} (episode {start_episode})")

    # Opponent pool — deque of frozen QNetwork snapshots
    # As we are doing self-play, the opponent is a past version of the network.
    # Playing against exact version of the live network would introduce cycles
    # where the live network learns to exploit weaknesses of itself.
    # By keeping a pool of past snapshots, we ensure a more stable and diverse learning environment.
    # Everytime, we sample a new opponent from the pool, meaning that we are not always playing against
    # the same opponent, stabilizing the training, preventing overfitting and playing against different
    # levels of difficulty.
    opponent_pool: deque = deque(maxlen=train_cfg.opponent_pool)
    opponent_pool.append(agent.snapshot())

    # The checkpoint directory
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    ckpt_dir = Path(train_cfg.checkpoint_dir) / timestamp
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    losses: dict[str, list[float]] = defaultdict(list)

    # Per-episode stats accumulated between log intervals
    ep_score_diffs: list[float] = []
    ep_team0_points: list[float] = []
    ep_wins: list[float] = []
    ep_schiebs: list[float] = []
    ep_trumps: list[int] = []   # final trump color chosen (0–3)

    # We will always have the player 0 and 2 in the "live" role, and 1 and 3 in the "frozen opponent" role.

    mlflow.set_experiment(train_cfg.mlflow_experiment)
    run_name = train_cfg.mlflow_run_name or f"dqn-{timestamp}"

    with mlflow.start_run(run_name=run_name):
        mlflow.log_params(cfg.model_dump())

        pbar = tqdm(
            range(start_episode, start_episode + train_cfg.episodes),
            desc="Training",
            unit="ep",
            dynamic_ncols=True,
        )

        for episode in pbar:
            opponent_net = random.choice(opponent_pool)

            # ----------------------------------------------------------------
            # Trump phase
            # ----------------------------------------------------------------
            # Reset the environment, choose a random player, get the hand
            obs, info = env.reset()
            phase = info["phase"] # always "trump_0a"
            chooser = env.trump_chooser
            trump_buf_pos: dict[Phase, int] = {}
            did_schieb = False

            # --- trump_0a ---
            mask = info["action_mask"]
            live_0a = chooser % 2 == 0
            action = (
                agent.select_action(obs, phase, mask)
                if live_0a
                else agent.select_action_frozen(opponent_net, obs, phase, mask)
            )

            if live_0a and action == SCHIEBEN:
                did_schieb = True

            if live_0a:
                buf = buffers.trump_0a
                trump_buf_pos[Phase.TRUMP_0A] = buf.position_to_write
                # done=True: the trump head makes exactly one decision per episode.
                # There is no future trump state to back up to, so (1-done) zeros
                # out the Q(next_obs) term. next_obs is irrelevant; zeros suffice.
                buf.add(obs=obs, action=action, reward=0.0,
                        next_obs=torch.zeros_like(obs), done=True, phase=Phase.TRUMP_0A)

            obs, _, terminated, _, info = env.step(action)
            phase = info["phase"]

            # --- trump_0b (only on SCHIEBEN) ---
            if phase == Phase.TRUMP_0B:
                partner = info["current_player"]
                live_0b = partner % 2 == 0
                mask = info["action_mask"]
                action_b = (
                    agent.select_action(obs, phase, mask)
                    if live_0b
                    else agent.select_action_frozen(opponent_net, obs, phase, mask)
                )
                if live_0b:
                    buf = buffers.trump_0b
                    trump_buf_pos[Phase.TRUMP_0B] = buf.position_to_write
                    buf.add(obs=obs, action=action_b, reward=0.0,
                            next_obs=torch.zeros_like(obs), done=True, phase=Phase.TRUMP_0B)

                obs, _, terminated, _, info = env.step(action_b)
                phase = info["phase"]

            # ----------------------------------------------------------------
            # Card phase — two-level transition buffering
            # ----------------------------------------------------------------
            # Problem: three separate concerns make naive per-step storage wrong.
            #
            #   1. Trick reward arrives only on the 4th card's step(). Players 1–3
            #      within a trick always see r=0, even though their cards determined
            #      the outcome.
            #
            #   2. next_obs immediately after a card is the *next player's*
            #      observation, which may be an opponent. That means Q(next_obs)
            #      would use the opponent's hand — semantically wrong.
            #
            #   3. The correct next_obs for seat X is seat X's observation at the
            #      START OF ITS NEXT TURN (in the following trick), not the
            #      trick winner's observation right after resolution.
            #
            # Solution — two-level buffer:
            #   pending_trick : {seat: (obs, action)}
            #       Collects live-seat plays within the current trick.
            #       At trick resolution, reward is known → move to waiting_next_turn.
            #
            #   waiting_next_turn : {seat: (obs, action, reward)}
            #       Holds transitions whose reward is known but next_obs is not yet.
            #       When it is *that seat's turn again* (next trick), obs at that
            #       moment is the correct next_obs → store the complete transition.
            #
            #   Last trick: done=True, so next_obs is multiplied by zero in the
            #       Bellman target and is irrelevant. Flush immediately with zeros.

            pending_trick:     dict[int, tuple] = {}  # {seat: (obs, action)}
            waiting_next_turn: dict[int, tuple] = {}  # {seat: (obs, action, reward)}
            card_step = 0

            while not terminated:
                current = info["current_player"]
                mask    = info["action_mask"]
                card_obs = obs
                live_c  = current % 2 == 0

                # If this seat has a completed transition waiting for next_obs,
                # the current obs IS that next_obs — store it now.
                if current in waiting_next_turn:
                    s, a, r = waiting_next_turn.pop(current)
                    buffers.card.add(obs=s, action=a, reward=r,
                                     next_obs=card_obs, done=False, phase=Phase.CARD)

                action = (
                    agent.select_action(card_obs, Phase.CARD, mask)
                    if live_c
                    else agent.select_action_frozen(opponent_net, card_obs, Phase.CARD, mask)
                )

                obs, reward, terminated, _, info = env.step(action)
                card_step += 1

                if live_c:
                    pending_trick[current] = (card_obs, action)

                # Trick resolved every 4 steps.
                if card_step % 4 == 0 or terminated:
                    for seat, (s, a) in pending_trick.items():
                        if terminated:
                            # Last trick: done=True zeroes the future term, so
                            # next_obs does not affect the Bellman target.
                            buffers.card.add(obs=s, action=a, reward=reward,
                                             next_obs=torch.zeros_like(s),
                                             done=True, phase=Phase.CARD)
                        else:
                            # Park until we see this seat again in the next trick.
                            waiting_next_turn[seat] = (s, a, reward)
                    pending_trick.clear()

            # ----------------------------------------------------------------
            # Episode done
            # ----------------------------------------------------------------
            scores = env.engine.team_scores
            score_diff = scores[0] - scores[1]

            r_final = 0.5 if score_diff > 0 else -0.5
            for trump_phase, pos in trump_buf_pos.items():
                agent.assign_trump_reward(trump_phase, pos, r_final)

            # Accumulate episode stats
            ep_score_diffs.append(float(score_diff))
            ep_team0_points.append(float(scores[0]))
            ep_wins.append(1.0 if score_diff > 0 else 0.0)
            ep_schiebs.append(1.0 if did_schieb else 0.0)
            ep_trumps.append(int(env.engine.trump))

            # ---- Learning steps ----
            for _ in range(train_cfg.learn_every):
                for ph in Phase:
                    loss = agent.learn(ph)
                    if loss is not None:
                        losses[ph].append(loss)

            # ---- Opponent pool update ----
            if (episode + 1) % train_cfg.opponent_update == 0:
                opponent_pool.append(agent.snapshot())

            # ---- tqdm postfix (every episode, cheap fields) ----
            pbar.set_postfix(
                {
                    ph:f"{sum(v)/len(v):.4f}" for ph, v in sorted(losses.items()) if v
                },
                refresh=False,
            )

            # ---- MLflow logging ----
            if (episode + 1) % train_cfg.log_interval == 0:
                step = episode + 1
                metrics: dict[str, float] = {}

                # Game outcome stats
                metrics["win_rate"]         = sum(ep_wins) / len(ep_wins)
                metrics["avg_score_diff"]   = sum(ep_score_diffs) / len(ep_score_diffs)
                metrics["avg_team0_points"] = sum(ep_team0_points) / len(ep_team0_points)
                metrics["schieben_rate"]    = sum(ep_schiebs) / len(ep_schiebs)

                # Trump distribution (fraction each suit was chosen)
                n_ep = len(ep_trumps)
                for suit in range(4):
                    metrics[f"trump_rate_{suit}"] = ep_trumps.count(suit) / n_ep

                # Loss per phase (mean since last log)
                for ph, v in losses.items():
                    if v:
                        metrics[f"loss/{ph}"] = sum(v) / len(v)

                # Epsilon per phase
                for ph in Phase:
                    metrics[f"epsilon/{ph}"] = agent.epsilon(ph)

                # Buffer fill
                for ph in Phase:
                    metrics[f"buffer_size/{ph}"] = len(buffers.buffer_for(ph))

                mlflow.log_metrics(metrics, step=step)

                # Reset accumulators
                ep_score_diffs.clear()
                ep_team0_points.clear()
                ep_wins.clear()
                ep_schiebs.clear()
                ep_trumps.clear()
                losses.clear()

            # ---- Checkpoint ----
            if (episode + 1) % train_cfg.save_interval == 0:
                path = ckpt_dir / f"dqn_ep{episode+1}.pt"
                torch.save(
                    {
                        "live_net":   agent.live_net.state_dict(),
                        "target_net": agent.target_net.state_dict(),
                        "optimizer":  agent.optimizer.state_dict(),
                        "steps_done": agent._steps_done,
                        "grad_steps": agent._grad_steps,
                        "episode":    episode + 1,
                        "config":     cfg.model_dump(),
                    },
                    path,
                )
                tqdm.write(f"  → checkpoint saved: {path}")

    tqdm.write("Training complete.")
