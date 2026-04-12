"""
jass/training/utils.py — Stateless helpers shared across all training loops.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Callable

import torch

from jass.constant import Phase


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
