import random
import torch

from jass.buffers.types import Transition
from jass.buffers.base import ReplayBuffer


class UniformBuffer(ReplayBuffer):
    """
    Standard experience replay with uniform random sampling.
    """

    def __init__(self, capacity: int):
        super().__init__(capacity)
        self._buffer: list[Transition] = []
        self._write = 0  # next position to overwrite (circular)

    def __len__(self) -> int:
        return len(self._buffer)

    @property
    def position_to_write(self) -> int:
        """Return the next position to write a new transition."""
        return self._write

    def add(
        self,
        obs: torch.Tensor,
        action: int,
        reward: float,
        next_obs: torch.Tensor,
        done: bool,
        phase: str,
    ):
        t = Transition(
            obs=obs,
            action=action,
            reward=reward,
            next_obs=next_obs,
            done=done,
            phase=phase,
        )
        if len(self._buffer) < self.capacity:
            self._buffer.append(t)
        else:
            # Overwrite oldest entry (circular buffer)
            self._buffer[self._write] = t
        self._write = (self._write + 1) % self.capacity

    def update_reward(self, pos: int, reward: float):
        """Retroactive trump reward update — same as PERBuffer."""
        if 0 <= pos < len(self._buffer):
            self._buffer[pos].reward = reward

    def update_priority(self, pos: int, td_error: float):
        """No-op: uniform buffer has no priorities to update."""
        pass

    def sample(
        self, batch_size: int
    ) -> tuple[list[Transition], list[int], torch.Tensor]:
        """
        Sample a batch uniformly at random.

        Returns the same (transitions, indices, weights) triple as PERBuffer.
        Weights are all 1.0 — multiplying by them leaves the loss unchanged,
        so the training loop code is identical for both buffer types.
        """
        assert len(self) >= batch_size, (
            f"Buffer has {len(self)} transitions, need at least {batch_size}"
        )
        indices = random.sample(range(len(self._buffer)), batch_size)
        transitions = [self._buffer[i] for i in indices]
        weights = torch.ones(batch_size, dtype=torch.float32)
        return transitions, indices, weights
