"""
jass/config/optuna.py — Pydantic models for Optuna hyperparameter search configs.

Two root models: DQNOptunaConfig and PPOOptunaConfig.
Each embeds a StudyConfig plus a typed search-space that mirrors the structure
of the corresponding training config (agent / network / training sections).

Search-space values are one of three leaf types:
    FloatParam       trial.suggest_float(name, low, high, log=...)
    IntParam         trial.suggest_int(name, low, high, step=...)
    CategoricalParam trial.suggest_categorical(name, choices)

Layer lists use LayersSearchSpace which encodes both the number of layers
(an IntParam) and the per-layer hyperparameters (one set shared across all
layers of that head for simplicity).
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any, Literal, Union

import yaml
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Primitive search-space types
# ---------------------------------------------------------------------------


class FloatParam(BaseModel):
    type: Literal["float"] = "float"
    low: float
    high: float
    log: bool = False


class IntParam(BaseModel):
    type: Literal["int"] = "int"
    low: int
    high: int
    step: int = 1


class CategoricalParam(BaseModel):
    type: Literal["categorical"] = "categorical"
    choices: list[Any]


SearchParam = Annotated[
    Union[FloatParam, IntParam, CategoricalParam],
    Field(discriminator="type"),
]


# ---------------------------------------------------------------------------
# Structured search spaces
# ---------------------------------------------------------------------------


class LayersSearchSpace(BaseModel):
    """Search space for a single MLP head's layer list.

    ``n_layers`` controls how many layers to create.  All layers within a head
    share the same sampled ``units``, ``layer_norm`` values
    (one sample per head per trial).
    """

    n_layers: IntParam
    units: SearchParam
    layer_norm: CategoricalParam = Field(
        default_factory=lambda: CategoricalParam(choices=[True, False])
    )


# ---- DQN ----


class DQNAgentSearchSpace(BaseModel):
    lr: SearchParam | None = None
    target_update: SearchParam | None = None


class DQNTrainingSearchSpace(BaseModel):
    learn_per_episode: SearchParam | None = None


class DQNNetworkSearchSpace(BaseModel):
    trump: LayersSearchSpace | None = None
    card: LayersSearchSpace | None = None


# ---- PPO ----


class PPOAgentSearchSpace(BaseModel):
    lr_actor: SearchParam | None = None
    lr_critic: SearchParam | None = None
    max_grad_norm: SearchParam | None = None
    n_epochs: SearchParam | None = None
    entropy_coef: SearchParam | None = None
    value_coef: SearchParam | None = None
    clip_epsilon: SearchParam | None = None


class ActorCriticNetworkSearchSpace(BaseModel):
    actor_trump: LayersSearchSpace | None = None
    actor_card: LayersSearchSpace | None = None
    critic: LayersSearchSpace | None = None


# ---------------------------------------------------------------------------
# Study-level config
# ---------------------------------------------------------------------------


class StudyConfig(BaseModel):
    name: str = "jass-optuna"
    n_trials: int = 50
    direction: Literal["maximize", "minimize"] = "maximize"
    eval_episodes: int = 50_000
    eval_games: int = 200  # games in the post-training evaluation tournament
    storage: str | None = None  # e.g. "sqlite:///optuna.db" for persistence
    n_jobs: int = 1  # parallel trials (>1 requires a persistent storage)


# ---------------------------------------------------------------------------
# Root optuna config (one per agent type)
# ---------------------------------------------------------------------------


class DQNOptunaConfig(BaseModel):
    """Optuna search config for DQN. ``base_config`` points to the base YAML."""

    base_config: str
    study: StudyConfig = Field(default_factory=StudyConfig)
    agent: DQNAgentSearchSpace = Field(default_factory=DQNAgentSearchSpace)
    training: DQNTrainingSearchSpace = Field(default_factory=DQNTrainingSearchSpace)
    network: DQNNetworkSearchSpace = Field(default_factory=DQNNetworkSearchSpace)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "DQNOptunaConfig":
        with open(path) as f:
            return cls.model_validate(yaml.safe_load(f))


class PPOOptunaConfig(BaseModel):
    """Optuna search config for PPO. ``base_config`` points to the base YAML."""

    base_config: str
    study: StudyConfig = Field(default_factory=StudyConfig)
    agent: PPOAgentSearchSpace = Field(default_factory=PPOAgentSearchSpace)
    actor_critic_network: ActorCriticNetworkSearchSpace = Field(
        default_factory=ActorCriticNetworkSearchSpace
    )

    @classmethod
    def from_yaml(cls, path: str | Path) -> "PPOOptunaConfig":
        with open(path) as f:
            return cls.model_validate(yaml.safe_load(f))
