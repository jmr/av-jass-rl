from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel

from jass.config.agent import AgentConfig
from jass.config.network import QNetworkConfig
from jass.config.replay_buffer import ReplayBufferConfig
from jass.config.training import TrainingConfig


class Config(BaseModel):
    """Root configuration object — wraps every sub-config."""

    training:      TrainingConfig
    replay_buffer: ReplayBufferConfig
    agent:         AgentConfig
    network:       QNetworkConfig

    @classmethod
    def from_yaml(cls, path: str | Path) -> "Config":
        """Load and validate a Config from a YAML file."""
        with open(path) as f:
            raw = yaml.safe_load(f)
        return cls.model_validate(raw)
