"""
jass/training/opponent_pool.py — Opponent pool for self-play training.

The pool is a fixed-size deque of frozen network snapshots used as the
opponent during training. Playing against past versions of the live network
(rather than the current one) stabilises training: the agent cannot exploit
a single fixed opponent and must learn a robust policy.

Usage:
    pool = OpponentPool(agent.snapshot(), maxlen=train_cfg.opponent_pool)

    # inside the training loop, after completing episodes:
    pool.step(
        completed_episodes,
        newly_completed,
        train_cfg.opponent_update,
        agent.snapshot,   # callable that returns a fresh frozen snapshot
    )
    opponent_net = pool.current
"""

from __future__ import annotations

import random
from collections import deque
from typing import Any, Callable


class OpponentPool:
    """Rolling pool of frozen network snapshots for self-play.

    Args:
        initial_snapshot : First snapshot to populate the pool with.
        maxlen           : Maximum number of snapshots to keep (oldest are
                           discarded when the pool is full).
    """

    def __init__(
        self, initial_snapshot: Any, maxlen: int, update_interval: int
    ) -> None:
        self._pool: deque = deque(maxlen=maxlen)
        self._pool.append(initial_snapshot)
        self.current: Any = initial_snapshot
        self.update_interval = update_interval

    def step(
        self,
        completed_episodes: int,
        newly_completed: int,
        snapshot_fn: Callable[[], Any],
    ) -> None:
        """Possibly add a new snapshot and refresh the current opponent.

        Called once per training iteration. Handles the case where
        *newly_completed* > 1 by checking every episode boundary between
        ``completed_episodes - newly_completed`` and ``completed_episodes``.

        Args:
            completed_episodes : Total episodes finished so far.
            newly_completed    : Episodes finished in the current iteration.
            update_interval    : Add a snapshot every this many episodes.
            snapshot_fn        : Zero-argument callable that returns a fresh
                                 frozen snapshot of the live network.
        """
        prev = completed_episodes - newly_completed
        for ep in range(prev + 1, completed_episodes + 1):
            if ep % self.update_interval == 0:
                self._pool.append(snapshot_fn())
                self.current = random.choice(list(self._pool))
