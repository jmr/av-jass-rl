"""
jass/buffers/az_buffer.py — Replay buffer for AlphaZero self-play data.

Each transition stores the information state, the MCTS visit-count policy,
the game outcome, the action mask, and the phase.  Unlike PER, sampling is
uniform — MCTS already prioritises informative positions by spending more
simulations on harder decisions.

z convention: always team-0 advantage = (team0_score − team1_score) / 157.
The training loop sets z = +score_diff for team-0 players (seats 0, 2) and
z = -score_diff for team-1 players (seats 1, 3) before adding to the buffer.
"""

import random
from collections import deque
from dataclasses import dataclass

import torch

from jass.constant import Phase


@dataclass
class AZTransition:
    obs: torch.Tensor    # information state at decision time
    pi: torch.Tensor     # normalised MCTS visit-count vector (n_actions,)
    z: float             # game outcome from this player's team perspective
    mask: torch.Tensor   # valid action mask (n_actions,)
    phase: Phase         # CARD or TRUMP_0A / TRUMP_0B


class AZBuffer:
    """Fixed-capacity FIFO replay buffer with uniform sampling.

    Args:
        capacity: Maximum number of transitions to store.  Oldest transitions
                  are evicted automatically when the buffer is full.
    """

    def __init__(self, capacity: int) -> None:
        self._buf: deque[AZTransition] = deque(maxlen=capacity)

    def add(self, transition: AZTransition) -> None:
        self._buf.append(transition)

    def sample(self, batch_size: int) -> list[AZTransition]:
        """Sample *batch_size* transitions uniformly at random (with replacement
        if the buffer has fewer than batch_size elements)."""
        n = len(self._buf)
        if n == 0:
            return []
        if n < batch_size:
            return random.choices(list(self._buf), k=batch_size)
        return random.sample(list(self._buf), batch_size)

    def __len__(self) -> int:
        return len(self._buf)
