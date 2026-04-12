from pathlib import Path

import yaml
from pydantic import BaseModel

from jass.config.agent import AgentConfig
from jass.config.network import ActorCriticNetworkConfig, QNetworkConfig
from jass.config.replay_buffer import ReplayBufferConfig
from jass.config.training import TrainingConfig


class Config(BaseModel):
    """Root configuration object — wraps every sub-config.

    DQN / Rainbow / AlphaZero configs supply `network` (QNetworkConfig).
    PPO configs supply `actor_critic_network`; `network` is left at None.
    DQN / Rainbow also supply `replay_buffer`; PPO and AlphaZero leave it None.
    """

    training: TrainingConfig
    agent: AgentConfig

    # Shared by DQN, Rainbow, and AlphaZero — all use the same trump/card
    # head structure defined in QNetworkConfig.
    replay_buffer: ReplayBufferConfig | None = None
    network: QNetworkConfig | None = None

    # PPO-specific
    actor_critic_network: ActorCriticNetworkConfig | None = None

    @classmethod
    def from_yaml(cls, path: str | Path) -> "Config":
        """Load and validate a Config from a YAML file."""
        with open(path) as f:
            raw = yaml.safe_load(f)
        return cls.model_validate(raw)
