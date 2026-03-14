
from abc import ABC, abstractmethod
from jass.buffers.types import Transition
import torch
class ReplayBuffer(ABC):
    """
    Base class for replay buffers.
    """
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.max_priority = 1.0  # for new transitions; may be overestimated after overwrites

    @property
    @abstractmethod
    def position_to_write(self) -> int:
        """Return the next position to write a new transition."""

    @abstractmethod
    def __len__(self) -> int:
        """Return the current number of transitions stored in the buffer."""
    
    @abstractmethod
    def add(
        self,
        obs:      torch.Tensor,
        action:   int,
        reward:   float,
        next_obs: torch.Tensor,
        done:     bool,
        phase:    str,
    ):
        """Store a new transition."""

    @abstractmethod
    def update_reward(self, pos: int, reward: float):
        """Retroactive trump reward update — same as PERBuffer."""
        
    @abstractmethod
    def update_priority(self, pos: int, td_error: float):
        """No-op: uniform buffer has no priorities to update."""
    
    @abstractmethod
    def sample(
        self, batch_size: int
    ) -> tuple[list[Transition], list[int], torch.Tensor]:
        """
        Sample a new batch of transitions.
        """
        