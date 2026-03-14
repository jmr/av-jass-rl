from __future__ import annotations

from typing import Annotated, Literal, Union

from pydantic import BaseModel, Field


class BufferConfig(BaseModel):
    """Base experience replay buffer configuration."""

    capacity_trump_0a: int = 20_000
    capacity_trump_0b: int = 10_000
    capacity_card:     int = 200_000

class PERBufferConfig(BufferConfig):
    """Prioritized Experience Replay buffer configuration."""

    type: Literal["per"] = "per"

    capacity_trump_0a: int   = 20_000
    capacity_trump_0b: int   = 10_000
    capacity_card:     int   = 200_000

    alpha:      float = 0.6      # priority exponent (0 = uniform, 1 = fully prioritised)
    beta_start: float = 0.4      # initial IS exponent
    beta_steps: int   = 100_000  # steps to anneal β → 1.0
    eps:        float = 1e-6     # minimum priority floor


class UniformBufferConfig(BufferConfig):
    """Uniform (non-prioritized) experience replay buffer configuration."""

    type: Literal["uniform"] = "uniform"

# Discriminated union — the `type` field selects the concrete model.
ReplayBufferConfig = Annotated[
    Union[PERBufferConfig, UniformBufferConfig],
    Field(discriminator="type"),
]
