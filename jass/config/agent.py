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
    eps_end: float = 0.05

    # Decay steps per phase (tune independently).
    eps_decay_steps_trump: int = 30_000
    eps_decay_steps_card: int = 1_000_000

    # Optimiser
    lr: float = 1e-4
    gradient_clip: float = 10.0

    # Training schedule
    batch_size: int = 256
    target_update: int = 1_000  # gradient steps between hard target copies
    min_buffer_size: int = 1_000  # minimum buffer fill before card learning starts
    min_buffer_size_trump: int = 100  # minimum buffer fill before trump learning starts


class PPOAgentConfig(BaseModel):
    """Hyperparameters for the PPO agent."""

    type: Literal["ppo"] = "ppo"

    # Discount and GAE
    gamma: float = 0.99
    gae_lambda: float = 0.95

    # PPO clipping and loss coefficients
    clip_epsilon: float = 0.2
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    n_epochs: int = 4  # PPO reuse epochs per rollout
    mini_batch_size: int = 256

    # Rollout collection: number of *live-player* transitions before each update
    rollout_steps: int = 2048

    # Optimiser (separate LRs allow critic to learn faster)
    lr_actor: float = 3e-4
    lr_critic: float = 3e-4
    max_grad_norm: float = 0.5


class RainbowAgentConfig(BaseModel):
    """Hyperparameters for Rainbow DQN (Double + PER + Dueling + Noisy + C51 + n-step)."""

    type: Literal["rainbow"] = "rainbow"

    # Discount
    gamma: float = 0.99

    # Multi-step returns (only applied to card play; trump is always 1-step + done)
    n_step: int = 3

    # C51 distributional RL
    n_atoms: int = 51
    v_min: float = -1.5  # covers card trick rewards ±~0.23 × 9 + terminal ±0.5
    v_max: float = 1.5

    # Optimizer (Adam with tuned eps from the Rainbow paper)
    lr: float = 6.25e-5
    gradient_clip: float = 10.0

    # Training schedule
    batch_size: int = 256
    target_update: int = 200  # gradient steps between hard target copies
    min_buffer_size: int = 3000
    min_buffer_size_trump: int = 1000


AgentConfig = Annotated[
    Union[DQNAgentConfig, PPOAgentConfig, RainbowAgentConfig],
    Field(discriminator="type"),
]
