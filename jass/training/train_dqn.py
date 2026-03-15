"""
jass/training/train_dqn.py — DQN self-play training loop (vectorized).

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
    num_envs = train_cfg.num_envs

    device = torch.device(cfg.training.device)
    envs = [JassEnv() for _ in range(num_envs)]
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
    # All envs share a single opponent_net so frozen inferences can be batched.
    opponent_pool: deque = deque(maxlen=train_cfg.opponent_pool)
    opponent_pool.append(agent.snapshot())
    opponent_net = opponent_pool[-1]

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
    ep_trumps: list[int] = []  # final trump color chosen (0–3)

    # We will always have the player 0 and 2 in the "live" role, and 1 and 3 in the "frozen opponent" role.

    trump_buf_pos = [{} for _ in range(num_envs)]  # {Phase: buffer position}
    did_schieb = [False] * num_envs
    pending_trick = [{} for _ in range(num_envs)]  # {seat: (obs, action)}
    waiting_next_turn = [{} for _ in range(num_envs)]  # {seat: (obs, action, reward)}
    card_step = [0] * num_envs

    # Initial reset — bring all envs to trump_0a
    obs_list = [None] * num_envs
    info_list = [None] * num_envs
    for i, env in enumerate(envs):
        obs_list[i], info_list[i] = env.reset()

    completed_episodes = start_episode

    mlflow.set_experiment(train_cfg.mlflow_experiment)
    run_name = train_cfg.mlflow_run_name or f"dqn-{timestamp}"

    with mlflow.start_run(run_name=run_name):
        mlflow.log_params(cfg.model_dump())

        pbar = tqdm(
            total=train_cfg.episodes,
            initial=0,
            desc="Training",
            unit="ep",
            dynamic_ncols=True,
        )

        while completed_episodes < start_episode + train_cfg.episodes:
            live_by_phase: dict[Phase, list[int]] = defaultdict(list)
            frozen_by_phase: dict[Phase, list[int]] = defaultdict(list)

            for i in range(num_envs):
                phase = info_list[i]["phase"]
                is_live = info_list[i]["current_player"] % 2 == 0
                if is_live:
                    live_by_phase[phase].append(i)
                else:
                    frozen_by_phase[phase].append(i)

            actions = [None] * num_envs

            for phase, idxs in live_by_phase.items():
                obs_b = torch.stack([obs_list[i] for i in idxs])
                masks_b = torch.stack([info_list[i]["action_mask"] for i in idxs])
                for idx, a in zip(
                    idxs, agent.select_actions_batch(obs_b, phase, masks_b)
                ):
                    actions[idx] = a

            for phase, idxs in frozen_by_phase.items():
                obs_b = torch.stack([obs_list[i] for i in idxs])
                masks_b = torch.stack([info_list[i]["action_mask"] for i in idxs])
                for idx, a in zip(
                    idxs,
                    agent.select_actions_frozen_batch(
                        opponent_net, obs_b, phase, masks_b
                    ),
                ):
                    actions[idx] = a

            # ----------------------------------------------------------------
            # Step every env, handle transitions per env
            # ----------------------------------------------------------------
            newly_completed = 0

            for i in range(num_envs):
                obs = obs_list[i]
                info = info_list[i]
                phase = info["phase"]
                current = info["current_player"]
                is_live = current % 2 == 0
                action = actions[i]

                # ----------------------------------------------------------------
                # Trump phase
                # ----------------------------------------------------------------
                # Reset the environment, choose a random player, get the hand
                if phase == Phase.TRUMP_0A and is_live:
                    if action == SCHIEBEN:
                        did_schieb[i] = True

                    buf = (
                        buffers.trump
                    )  # merged trump buffer (0a + 0b share one buffer)
                    trump_buf_pos[i][Phase.TRUMP_0A] = buf.position_to_write
                    # done=True: the trump head makes exactly one decision per episode.
                    # There is no future trump state to back up to, so (1-done) zeros
                    # out the Q(next_obs) term. next_obs is irrelevant; zeros suffice.
                    buf.add(
                        obs=obs,
                        action=action,
                        reward=0.0,
                        next_obs=torch.zeros_like(obs),
                        done=True,
                        phase=Phase.TRUMP_0A,
                    )

                # --- trump_0b (only on SCHIEBEN) ---
                elif phase == Phase.TRUMP_0B and is_live:
                    buf = buffers.trump
                    trump_buf_pos[i][Phase.TRUMP_0B] = buf.position_to_write
                    buf.add(
                        obs=obs,
                        action=action,
                        reward=0.0,
                        next_obs=torch.zeros_like(obs),
                        done=True,
                        phase=Phase.TRUMP_0B,
                    )

                # ----------------------------------------------------------------
                # Card phase — two-level transition buffering
                # ----------------------------------------------------------------
                #
                # Two-level buffer:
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
                elif phase == Phase.CARD:
                    # If this seat has a completed transition waiting for next_obs,
                    # the current obs IS that next_obs — store it now.
                    if current in waiting_next_turn[i]:
                        s, a, r = waiting_next_turn[i].pop(current)
                        buffers.card.add(
                            obs=s,
                            action=a,
                            reward=r,
                            next_obs=obs,
                            done=False,
                            phase=Phase.CARD,
                        )

                obs, reward, terminated, _, info = envs[i].step(action)

                if phase == Phase.CARD:
                    card_step[i] += 1

                    if is_live:
                        pending_trick[i][current] = (obs_list[i], action)

                    # Trick resolved every 4 steps.
                    if card_step[i] % 4 == 0 or terminated:
                        for seat, (s, a) in pending_trick[i].items():
                            if terminated:
                                # Last trick: done=True zeroes the future term, so
                                # next_obs does not affect the Bellman target.
                                buffers.card.add(
                                    obs=s,
                                    action=a,
                                    reward=reward,
                                    next_obs=torch.zeros_like(s),
                                    done=True,
                                    phase=Phase.CARD,
                                )
                            else:
                                # Park until we see this seat again in the next trick.
                                waiting_next_turn[i][seat] = (s, a, reward)
                        pending_trick[i].clear()

                if terminated:
                    scores = envs[i].engine.team_scores
                    score_diff = scores[0] - scores[1]

                    r_final = 0.5 if score_diff > 0 else -0.5
                    for trump_phase, pos in trump_buf_pos[i].items():
                        agent.assign_trump_reward(trump_phase, pos, r_final)

                    # Accumulate episode stats
                    ep_score_diffs.append(float(score_diff))
                    ep_team0_points.append(float(scores[0]))
                    ep_wins.append(1.0 if score_diff > 0 else 0.0)
                    ep_schiebs.append(1.0 if did_schieb[i] else 0.0)
                    ep_trumps.append(int(envs[i].engine.trump))

                    # Reset per-env state
                    trump_buf_pos[i] = {}
                    did_schieb[i] = False
                    card_step[i] = 0
                    pending_trick[i] = {}
                    waiting_next_turn[i] = {}

                    obs, info = envs[i].reset()
                    completed_episodes += 1
                    newly_completed += 1

                obs_list[i] = obs
                info_list[i] = info

            if newly_completed == 0:
                continue

            # ---- Learning steps ----
            # Iterate over unique buffer phases only: TRUMP_0A covers both trump phase.
            # CARD covers card play.
            for _ in range(train_cfg.learn_per_episode * newly_completed):
                for ph in (Phase.TRUMP_0A, Phase.CARD):
                    loss = agent.learn(ph)
                    if loss is not None:
                        losses[ph].append(loss)

            # ---- Opponent pool update ----
            prev = completed_episodes - newly_completed
            # As we finish multiple episodes at once,
            # we may have cross opponent_update boundaries — add a snapshot for each one we cross.
            for ep in range(prev + 1, completed_episodes + 1):
                if ep % train_cfg.opponent_update == 0:
                    opponent_pool.append(agent.snapshot())
                    opponent_net = random.choice(opponent_pool)

            pbar.update(newly_completed)
            pbar.set_postfix(
                {ph: f"{sum(v) / len(v):.4f}" for ph, v in sorted(losses.items()) if v},
                refresh=False,
            )

            # ---- MLflow logging ----
            # Same logic as before, as we may have completed multiple episodes at once,
            # we check if we crossed the log_interval boundary to log metrics.
            need_to_log = (completed_episodes // train_cfg.log_interval) > (
                (completed_episodes - newly_completed) // train_cfg.log_interval
            )
            if need_to_log:
                step = completed_episodes
                metrics: dict[str, float] = {}

                # Game outcome stats
                metrics["win_rate"] = sum(ep_wins) / len(ep_wins)
                metrics["avg_score_diff"] = sum(ep_score_diffs) / len(ep_score_diffs)
                metrics["avg_team0_points"] = sum(ep_team0_points) / len(
                    ep_team0_points
                )
                metrics["schieben_rate"] = sum(ep_schiebs) / len(ep_schiebs)

                # Trump distribution (fraction each suit was chosen)
                n_ep = len(ep_trumps)
                for suit in range(4):
                    metrics[f"trump_rate_{suit}"] = ep_trumps.count(suit) / n_ep

                # Loss per phase (mean since last log)
                for ph, v in losses.items():
                    if v:
                        metrics[f"loss/{ph}"] = sum(v) / len(v)

                # Epsilon and buffer fill — use unique phases (trump_0b shares trump_0a's buffer)
                for ph in (Phase.TRUMP_0A, Phase.CARD):
                    metrics[f"epsilon/{ph}"] = agent.epsilon(ph)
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
            # Same logic as before, as we may have completed multiple episodes at once,
            # we check if we crossed the save_interval boundary to save checkpoints.
            need_to_save = (completed_episodes // train_cfg.save_interval) > (
                (completed_episodes - newly_completed) // train_cfg.save_interval
            )
            if need_to_save:
                path = ckpt_dir / f"dqn_ep{completed_episodes}.pt"
                torch.save(
                    {
                        "live_net": agent.live_net.state_dict(),
                        "target_net": agent.target_net.state_dict(),
                        "optimizer": agent.optimizer.state_dict(),
                        "steps_done": agent._steps_done,
                        "grad_steps": agent._grad_steps,
                        "episode": completed_episodes,
                        "config": cfg.model_dump(),
                    },
                    path,
                )
                tqdm.write(f"  → checkpoint saved: {path}")

        pbar.close()

    tqdm.write("Training complete.")
