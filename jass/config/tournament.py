from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, model_validator


class TeamConfig(BaseModel):
    """Configuration for one side of the tournament."""

    type: Literal["random", "rule_based", "dqn", "pimc"] = "random"

    # Required when type == "dqn"; ignored otherwise.
    checkpoint: str | None = None

    # Optional path to the YAML training config used to build the DQN network.
    # Falls back to the config embedded inside the checkpoint when None.
    config: str | None = None

    @model_validator(mode="after")
    def _checkpoint_required_for_dqn(self) -> "TeamConfig":
        if self.type == "dqn" and self.checkpoint is None:
            raise ValueError("'checkpoint' is required when type is 'dqn'")
        return self


class TournamentConfig(BaseModel):
    """Root configuration for a tournament run."""

    team0: TeamConfig  # agent under evaluation (seats 0 & 2)
    team1: TeamConfig  # opponent (seats 1 & 3)

    games: int = 1_000
    device: Literal["cpu", "cuda", "mps"] = "cpu"
    seed: int = 42

    # When set, results are saved to <save_dir>/<team0>_vs_<team1>.json
    save_dir: str | None = None

    @classmethod
    def from_yaml(cls, path: str | Path) -> "TournamentConfig":
        with open(path) as f:
            raw = yaml.safe_load(f)
        return cls.model_validate(raw)
