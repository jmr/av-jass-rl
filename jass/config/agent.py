from __future__ import annotations

from typing import Annotated, Literal, Union

from pydantic import BaseModel, Field


class DQNAgentConfig(BaseModel):
    """Hyperparameters for the Double-DQN agent."""

    type: Literal["dqn"] = "dqn"

    # Discount
    gamma: float = 0.99

    # ε-greedy exploration — shared start/end, per-phase decay steps.
    # Card generates ~18 actions/episode vs ~1 for trump, so their natural
    # exploration horizons differ by ~18×. Each phase decays independently.
    eps_start: float = 1.0
    eps_end:   float = 0.05

    # Decay steps per phase (tune independently).
    # trump_0b is rarest (only on Schieben) so it needs the fewest steps.
    eps_decay_steps_trump_0a: int = 20_000
    eps_decay_steps_trump_0b: int = 10_000
    eps_decay_steps_card:     int = 1_000_000

    # Optimiser
    lr: float = 1e-4
    gradient_clip: float = 10.0

    # Training schedule
    batch_size:      int = 256
    target_update:   int = 1_000   # gradient steps between hard target copies
    min_buffer_size: int = 1_000   # minimum buffer fill before learning starts
    min_buffer_size_trump: int = 10  # separate threshold for trump phases (rarer)


# Discriminated union — add more agent types here as the project grows.
AgentConfig = Annotated[
    Union[DQNAgentConfig],          # extend: Union[DQNAgentConfig, SACAgentConfig, ...]
    Field(discriminator="type"),
]
