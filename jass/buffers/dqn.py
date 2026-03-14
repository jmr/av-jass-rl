from __future__ import annotations

from typing import Union

from jass.config.replay_buffer import PERBufferConfig, UniformBufferConfig
from jass.constant import Phase
from jass.buffers.per import PERBuffer
from jass.buffers.uniform import UniformBuffer

Buffer = Union[PERBuffer, UniformBuffer]


class DQNBuffers:
    """
    Container for the three per-phase replay buffers used by DQN.

    The concrete buffer type (PER or Uniform) is determined by the config
    passed to `default()`. Both share the same interface (add / sample /
    update_reward / update_priority) so the training loop is identical for
    either variant.

    Usage:
        buffers = DQNBuffers.default(PERBufferConfig())
        buffers = DQNBuffers.default(UniformBufferConfig())
        buffers.trump_0a.add(...)
        buffers.card.add(...)
    """

    def __init__(self, trump_0a: Buffer, trump_0b: Buffer, card: Buffer):
        self.trump_0a = trump_0a
        self.trump_0b = trump_0b
        self.card     = card

    @classmethod
    def default(
        cls,
        config: Union[PERBufferConfig, UniformBufferConfig],
    ) -> "DQNBuffers":
        """
        Build the three buffers from a replay-buffer config.

        Args:
            config : A PERBufferConfig or UniformBufferConfig.
                     Defaults to PERBufferConfig() (standard PER with
                     the capacities from RL_PLAN.md) when omitted.
        """
        if config.type == "per":
            def _make(capacity: int) -> PERBuffer:
                return PERBuffer(
                    capacity=capacity,
                    alpha=config.alpha,
                    beta_start=config.beta_start,
                    beta_steps=config.beta_steps,
                    eps=config.eps,
                )
        elif config.type == "uniform":
            def _make(capacity: int) -> UniformBuffer:
                return UniformBuffer(capacity=capacity)
        else:
            raise ValueError(f"Unknown buffer type: {config.type!r}")

        return cls(
            trump_0a = _make(config.capacity_trump_0a),
            trump_0b = _make(config.capacity_trump_0b),
            card = _make(config.capacity_card),
        )

    def buffer_for(self, phase: Phase) -> Buffer:
        """Return the buffer corresponding to a phase."""
        if phase == Phase.TRUMP_0A:
            return self.trump_0a
        if phase == Phase.TRUMP_0B:
            return self.trump_0b
        if phase == Phase.CARD:
            return self.card
        raise ValueError(f"Unknown phase: {phase!r}")
