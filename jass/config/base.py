from pathlib import Path

import yaml
from pydantic import BaseModel

from jass.config.agent import AgentConfig
from jass.config.network import ActorCriticNetworkConfig, QNetworkConfig
from jass.config.replay_buffer import ReplayBufferConfig
from jass.config.training import TrainingConfig


class Config(BaseModel):
    """Root configuration object — wraps every sub-config.

    DQN configs supply `replay_buffer` + `network`.
    PPO configs supply `actor_critic_network`; `replay_buffer` and `network`
    are left at None and are not used.
    """

    training: TrainingConfig
    agent: AgentConfig

    # DQN-specific (optional for PPO)
    replay_buffer: ReplayBufferConfig | None = None
    network: QNetworkConfig | None = None

    # PPO-specific (optional for DQN)
    actor_critic_network: ActorCriticNetworkConfig | None = None

    @classmethod
    def from_yaml(cls, path: str | Path) -> "Config":
        """Load and validate a Config from a YAML file."""
        with open(path) as f:
            raw = yaml.safe_load(f)
        return cls.model_validate(raw)
