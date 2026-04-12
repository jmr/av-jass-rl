"""
jass/training/train_az.py — AlphaZero self-play training loop.

Called by train.py when cfg.agent.type == "az".
Do not call this module directly; use:

    python -m jass.training.train configs/az.yaml

Architecture
────────────
Each iteration:
  1. Self-play  — play `games_per_iter` games using AlphaZeroPIMC.
                  All 4 seats use the current live network (pure self-play).
                  Every decision collects (obs, π, mask, phase, player).
                  At game end z is assigned retroactively.
  2. Train      — sample mini-batches from the replay buffer, minimise
                  cross-entropy(π, policy_logits) + MSE(z, value).
  3. Pool/ckpt  — snapshot the network into the opponent pool and save
                  a checkpoint at the configured interval.

Value convention (see also networks/alpha_zero.py):
    z = +score_diff / 157   for team-0 players (seats 0, 2)
    z = -score_diff / 157   for team-1 players (seats 1, 3)
Both the value head and z targets are always "my team's advantage", consistent
with the relative encoding used throughout the rest of the codebase.
"""

import mlflow
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from jass.agents.az_pimc import AlphaZeroPIMC
from jass.buffers.az_buffer import AZBuffer, AZTransition
from jass.config.base import Config
from jass.constant import Phase
from jass.environment.env import JassEnv
from jass.networks.alpha_zero import AlphaZeroNetwork
from jass.training.monitor import TrainingMonitor
from jass.training.utils import make_checkpoint_dir


# ---------------------------------------------------------------------------
# Self-play game collection
# ---------------------------------------------------------------------------


def _play_game(
    net: AlphaZeroNetwork,
    env: JassEnv,
    agent_cfg,
    device: torch.device,
    temperature: float = 1.0,
) -> list[AZTransition]:
    """Play one self-play game and return the completed transitions.

    All 4 seats use *net* via AlphaZeroPIMC.  Observations and MCTS policies
    are recorded at each decision point; z is filled in retroactively at the
    end of the game.

    Args:
        temperature: 1.0 → sample action from π (exploration during training).
                     0.0 → argmax(π) (deterministic for evaluation).
    """
    agent = AlphaZeroPIMC(
        net=net,
        env=env,
        K=agent_cfg.K,
        n_sims=agent_cfg.n_sims,
        c=agent_cfg.c_puct,
        device=device,
    )

    obs, info = env.reset()
    pending: list[tuple] = []  # (obs, pi, mask, phase, player)
    move_num = 0  # counts decisions (trump + card) for temperature scheduling

    while True:
        player = info["current_player"]
        phase = info["phase"]
        mask = info["action_mask"]

        pi, greedy_action = agent.get_policy(obs, mask, phase, training=True)

        # Temperature scheduling: sample from π for the first `temperature_moves`
        # decisions to generate diverse training data, then switch to argmax.
        # The threshold applies to the raw external temperature arg too — callers
        # can override with temperature=0.0 to force greedy play (e.g. evaluation).
        use_temperature = temperature > 0 and move_num < agent_cfg.temperature_moves
        if use_temperature:
            action = int(torch.multinomial(pi.clamp(min=1e-8), 1).item())
        else:
            action = greedy_action

        pending.append((obs.clone(), pi.clone(), mask.clone(), phase, player))
        move_num += 1

        obs, _reward, terminated, _truncated, info = env.step(action)

        if terminated:
            break

    # Fill in z retroactively: same game outcome for all transitions,
    # sign-flipped per team so the value head always predicts
    # "my team's advantage" regardless of seat.
    score_diff = env.engine.team_scores[0] - env.engine.team_scores[1]
    z_base = score_diff / 157.0

    transitions = []
    for t_obs, t_pi, t_mask, t_phase, t_player in pending:
        sign = 1 if t_player % 2 == 0 else -1
        transitions.append(
            AZTransition(
                obs=t_obs,
                pi=t_pi,
                z=sign * z_base,
                mask=t_mask,
                phase=t_phase,
            )
        )
    return transitions


# ---------------------------------------------------------------------------
# Loss computation
# ---------------------------------------------------------------------------


def _az_loss(
    net: AlphaZeroNetwork,
    batch: list[AZTransition],
    device: torch.device,
) -> torch.Tensor:
    """Combined policy + value loss over a mixed-phase mini-batch.

    Policy loss  : cross-entropy between MCTS π and network log-softmax.
                   Equivalent to minimising KL(π ‖ p_net) since π is fixed.
    Value loss   : MSE between network value prediction and game outcome z.

    Card and trump transitions are grouped separately because they feed
    different network heads (card vs trump).
    """
    card_batch = [t for t in batch if t.phase == Phase.CARD]
    trump_batch = [t for t in batch if t.phase != Phase.CARD]

    total_loss = torch.zeros(1, device=device)

    for sub_batch, phase in [
        (card_batch, Phase.CARD),
        (trump_batch, Phase.TRUMP_0A),
    ]:
        if not sub_batch:
            continue

        obs_b = torch.stack([t.obs for t in sub_batch]).to(device)
        pi_b = torch.stack([t.pi for t in sub_batch]).to(device)
        z_b = torch.tensor(
            [t.z for t in sub_batch], dtype=torch.float32, device=device
        )

        policy_logits, value = net(obs_b, phase)

        # Policy: cross-entropy with MCTS soft targets.
        # Using log_softmax + dot product avoids numerical issues from
        # taking log of potentially near-zero softmax outputs.
        policy_loss = -(pi_b * F.log_softmax(policy_logits, dim=-1)).sum(-1).mean()

        value_loss = F.mse_loss(value, z_b)

        total_loss += + policy_loss + value_loss

    return total_loss


# ---------------------------------------------------------------------------
# Training entry point
# ---------------------------------------------------------------------------


def train(cfg: Config) -> AlphaZeroNetwork:
    assert cfg.network is not None, (
        "AlphaZero requires a network section in config"
    )

    agent_cfg = cfg.agent
    train_cfg = cfg.training
    device = torch.device(train_cfg.device)

    net = AlphaZeroNetwork(cfg.network).to(device)
    optimizer = torch.optim.Adam(
        net.parameters(),
        lr=agent_cfg.lr,
        weight_decay=agent_cfg.weight_decay,
    )

    # Optional checkpoint resume
    start_episode = 0
    if train_cfg.checkpoint:
        ckpt = torch.load(train_cfg.checkpoint, map_location=device)
        net.load_state_dict(ckpt["net"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_episode = ckpt.get("episode", 0)
        tqdm.write(f"Resumed from {train_cfg.checkpoint} (episode {start_episode})")

    buffer = AZBuffer(capacity=agent_cfg.buffer_capacity)
    ckpt_dir = make_checkpoint_dir(train_cfg.checkpoint_dir)
    monitor = TrainingMonitor(
        train_cfg, train_cfg.episodes, initial_episode=start_episode
    )
    env = JassEnv()
    completed_episodes = start_episode

    mlflow.set_experiment(train_cfg.mlflow_experiment)

    with mlflow.start_run(run_name=train_cfg.mlflow_run_name):
        mlflow.log_params(cfg.model_dump())

        while completed_episodes < start_episode + train_cfg.episodes:
            # ----------------------------------------------------------------
            # 1. Self-play collection
            # ----------------------------------------------------------------
            net.eval()
            newly_completed = 0
            for _ in range(agent_cfg.games_per_iter):
                transitions = _play_game(net, env, agent_cfg, device, temperature=1.0)
                for t in transitions:
                    buffer.add(t)
                newly_completed += 1

            completed_episodes += newly_completed

            # ----------------------------------------------------------------
            # 2. Training phase
            # ----------------------------------------------------------------
            if len(buffer) >= agent_cfg.min_buffer_size:
                net.train()
                total_loss = 0.0
                for _ in range(agent_cfg.train_steps_per_iter):
                    batch = buffer.sample(agent_cfg.batch_size)
                    loss = _az_loss(net, batch, device)

                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(
                        net.parameters(), max_norm=agent_cfg.gradient_clip
                    )
                    optimizer.step()

                    total_loss += loss.item()

                monitor.record_loss(
                    "loss/total", total_loss / agent_cfg.train_steps_per_iter
                )

            monitor.update_bar(newly_completed)

            # ----------------------------------------------------------------
            # 3. Logging + checkpoint
            # ----------------------------------------------------------------
            if monitor.should_log(completed_episodes, newly_completed):
                monitor.flush_metrics(step=completed_episodes, extra={})

            if monitor.should_save(completed_episodes, newly_completed):
                path = ckpt_dir / f"az_ep{completed_episodes}.pt"
                torch.save(
                    {
                        "net": net.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "episode": completed_episodes,
                        "config": cfg.model_dump(),
                    },
                    path,
                )
                tqdm.write(f"  → checkpoint saved: {path}")

        monitor.close()

    tqdm.write("Training complete.")
    return net
