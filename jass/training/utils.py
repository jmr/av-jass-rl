"""
jass/training/utils.py — Stateless helpers shared across all training loops.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Callable

import torch
from tqdm import tqdm

from jass.constant import Phase
from jass.environment.env import SCHIEBEN

if TYPE_CHECKING:
    from jass.buffers import DQNBuffers
    from jass.config.base import Config
    from jass.config.training import TrainingConfig
    from jass.training.monitor import TrainingMonitor
    from jass.training.opponent_pool import OpponentPool
    from jass.agents.dqn import DQNAgent
    from jass.agents.rainbow_dqn import RainbowDQNAgent
    from jass.environment.env import JassEnv


def make_checkpoint_dir(base_dir: str | Path) -> Path:
    """Create and return a timestamped sub-directory inside *base_dir*."""
    ckpt_dir = Path(base_dir) / datetime.now().strftime("%Y%m%d-%H%M%S")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    return ckpt_dir


def crossed_interval(completed: int, newly_completed: int, interval: int) -> bool:
    """Return True if the episode counter crossed an *interval* boundary.

    Works correctly when *newly_completed* > 1 (multiple envs finishing in the
    same iteration): any boundary between *completed - newly_completed* and
    *completed* counts.
    """
    return (completed // interval) > ((completed - newly_completed) // interval)


def batch_actions(
    obs_list: list[torch.Tensor],
    info_list: list[dict],
    live_fn: Callable[[torch.Tensor, Phase, torch.Tensor], list[int]],
    frozen_fn: Callable[[torch.Tensor, Phase, torch.Tensor], list[int]],
) -> list[int | None]:
    """Batch-select actions for all environments in one forward pass per phase.

    Environments are split into "live" (seats 0 / 2, trained agent) and
    "frozen" (seats 1 / 3, opponent snapshot), then grouped by phase so each
    network head is called exactly once per phase per iteration.

    Args:
        obs_list  : Current observation for each env.
        info_list : Current info dict for each env (must contain "phase",
                    "current_player", "action_mask").
        live_fn   : ``(obs_batch, phase, mask_batch) → list[int]``
                    Callable that returns actions for the live agent.
        frozen_fn : ``(obs_batch, phase, mask_batch) → list[int]``
                    Callable that returns actions for the frozen opponent.

    Returns:
        List of integer actions, one per env (None entries should never survive
        if every env has a valid phase).
    """
    num_envs = len(obs_list)
    live_by_phase: dict[Phase, list[int]] = defaultdict(list)
    frozen_by_phase: dict[Phase, list[int]] = defaultdict(list)

    for i in range(num_envs):
        phase = info_list[i]["phase"]
        is_live = info_list[i]["current_player"] % 2 == 0
        (live_by_phase if is_live else frozen_by_phase)[phase].append(i)

    actions: list[int | None] = [None] * num_envs

    for phase, idxs in live_by_phase.items():
        obs_b = torch.stack([obs_list[i] for i in idxs])
        masks_b = torch.stack([info_list[i]["action_mask"] for i in idxs])
        for idx, a in zip(idxs, live_fn(obs_b, phase, masks_b)):
            actions[idx] = a

    for phase, idxs in frozen_by_phase.items():
        obs_b = torch.stack([obs_list[i] for i in idxs])
        masks_b = torch.stack([info_list[i]["action_mask"] for i in idxs])
        for idx, a in zip(idxs, frozen_fn(obs_b, phase, masks_b)):
            actions[idx] = a

    return actions


def buffer_trump_step(
    phase: Phase,
    obs: torch.Tensor,
    action: int,
    buffers: "DQNBuffers",
    trump_buf_pos: dict,
) -> bool:
    """Record a trump transition and return True if the action was SCHIEBEN.

    Called only for live players (seats 0 / 2). Trump transitions always use
    ``done=True`` because the trump head makes exactly one decision per episode;
    ``(1 - done)`` zeroes out the future-value term so ``next_obs`` is irrelevant.

    Args:
        phase         : ``Phase.TRUMP_0A`` or ``Phase.TRUMP_0B``.
        obs           : Current observation tensor.
        action        : Chosen trump action.
        buffers       : Shared replay buffers.
        trump_buf_pos : Per-env dict ``{Phase → buffer_position}``; updated in-place.

    Returns:
        ``True`` when ``phase == TRUMP_0A`` and ``action == SCHIEBEN``, so the
        caller can set its ``did_schieb`` flag without re-checking.
    """
    buf = buffers.trump
    trump_buf_pos[phase] = buf.position_to_write
    buf.add(
        obs=obs,
        action=action,
        reward=0.0,
        next_obs=torch.zeros_like(obs),
        done=True,
        phase=phase,
    )
    return phase == Phase.TRUMP_0A and action == SCHIEBEN


def on_episode_end(
    env: "JassEnv",
    agent: "DQNAgent" | "RainbowDQNAgent",
    monitor: "TrainingMonitor",
    trump_buf_pos: dict,
    did_schieb: bool,
) -> tuple[torch.Tensor, dict]:
    """Handle the termination of one episode.

    Retroactively patches the trump buffer reward, records episode stats in
    the monitor, and resets the environment.

    Args:
        env           : The ``JassEnv`` instance for this episode.
        agent         : Live agent (must implement ``assign_trump_reward``).
        monitor       : ``TrainingMonitor`` to record episode outcome.
        trump_buf_pos : ``{Phase → buffer_position}`` for this episode.
        did_schieb    : Whether the live player schiebed this episode.

    Returns:
        ``(obs, info)`` from ``env.reset()`` — the starting state for the next episode.
    """
    scores = env.engine.team_scores
    score_diff = scores[0] - scores[1]
    r_final = 0.5 if score_diff > 0 else -0.5
    for trump_phase, pos in trump_buf_pos.items():
        agent.assign_trump_reward(trump_phase, pos, r_final)
    monitor.record_episode(
        score_diff, float(scores[0]), did_schieb, int(env.engine.trump)
    )
    return env.reset()


def post_iteration(
    agent: "DQNAgent" | "RainbowDQNAgent",
    pool: "OpponentPool",
    monitor: "TrainingMonitor",
    ckpt_dir: Path,
    completed_episodes: int,
    newly_completed: int,
    train_cfg: "TrainingConfig",
    cfg: "Config",
    prefix: str,
    extra_checkpoint_keys: dict | None = None,
) -> None:
    """Run the standard end-of-iteration bookkeeping shared by DQN and Rainbow.

    Covers: learning steps, opponent-pool update, progress-bar update,
    MLflow metric flush, and checkpoint saving.

    Args:
        agent                 : Live agent (must implement ``learn`` and ``snapshot``).
        pool                  : Opponent pool for self-play.
        monitor               : ``TrainingMonitor`` instance.
        ckpt_dir              : Directory in which to write checkpoint files.
        completed_episodes    : Total episodes finished so far.
        newly_completed       : Episodes finished in this iteration.
        train_cfg             : Training config (learn_per_episode, etc.).
        cfg                   : Full config (for ``cfg.model_dump()`` in checkpoint).
        prefix                : Checkpoint filename prefix (e.g. ``"dqn"`` or ``"rainbow"``).
        extra_checkpoint_keys : Any additional keys to merge into the checkpoint dict
                                (e.g. ``{"steps_done": agent._steps_done}`` for DQN).
    """
    for _ in range(train_cfg.learn_per_episode * newly_completed):
        for ph in (Phase.TRUMP_0A, Phase.CARD):
            loss = agent.learn(ph)
            if loss is not None:
                monitor.record_loss(str(ph), loss)

    pool.step(completed_episodes, newly_completed, agent.snapshot)
    monitor.update_bar(newly_completed)

    if monitor.should_log(completed_episodes, newly_completed):
        monitor.flush_metrics(step=completed_episodes)

    if monitor.should_save(completed_episodes, newly_completed):
        path = ckpt_dir / f"{prefix}_ep{completed_episodes}.pt"
        ckpt: dict = {
            "live_net": agent.live_net.state_dict(),
            "target_net": agent.target_net.state_dict(),
            "optimizer": agent.optimizer.state_dict(),
            "grad_steps": agent._grad_steps,
            "episode": completed_episodes,
            "config": cfg.model_dump(),
        }
        if extra_checkpoint_keys:
            ckpt.update(extra_checkpoint_keys)
        torch.save(ckpt, path)
        tqdm.write(f"  → checkpoint saved: {path}")
