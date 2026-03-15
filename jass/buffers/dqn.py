from __future__ import annotations

from typing import Union

from jass.config.replay_buffer import PERBufferConfig, UniformBufferConfig
from jass.constant import Phase
from jass.buffers.per import PERBuffer
from jass.buffers.uniform import UniformBuffer

Buffer = Union[PERBuffer, UniformBuffer]


class DQNBuffers:
    """
    Container for the two per-phase replay buffers used by DQN.

    TRUMP_0A and TRUMP_0B share a single trump buffer. Both phases use the
    same 37-dim observation (hand + schieben_flag) and the same 5-action head,
    so pooling their transitions gives the trump head more and more diverse data.

    The concrete buffer type (PER or Uniform) is determined by the config
    passed to `default()`. Both share the same interface (add / sample /
    update_reward / update_priority) so the training loop is identical for
    either variant.

    Usage:
        buffers = DQNBuffers.default(PERBufferConfig())
        buffers = DQNBuffers.default(UniformBufferConfig())
        buffers.trump.add(...)
        buffers.card.add(...)
    """

    def __init__(self, trump: Buffer, card: Buffer):
        self.trump = trump
        self.card = card

    @classmethod
    def default(
        cls,
        config: Union[PERBufferConfig, UniformBufferConfig],
    ) -> "DQNBuffers":
        """Build the two buffers from a replay-buffer config."""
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
            trump=_make(config.capacity_trump),
            card=_make(config.capacity_card),
        )

    def buffer_for(self, phase: Phase) -> Buffer:
        """Return the buffer corresponding to a phase. Both trump phases share one buffer."""
        if phase in (Phase.TRUMP_0A, Phase.TRUMP_0B):
            return self.trump
        if phase == Phase.CARD:
            return self.card
        raise ValueError(f"Unknown phase: {phase!r}")
