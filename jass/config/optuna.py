"""
jass/config/optuna.py — Pydantic models for Optuna hyperparameter search configs.

Three root models: DQNOptunaConfig, PPOOptunaConfig, RainbowOptunaConfig.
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
    # Whether to add a residual connection around every pair of layers.
    # None means the param is not tuned (use the base config value).
    residual: CategoricalParam | None = None


# ---- DQN ----
class DQNAgentSearchSpace(BaseModel):
    lr: SearchParam | None = None
    gamma: SearchParam | None = None
    eps_end: SearchParam | None = None
    eps_decay_steps_card: SearchParam | None = None
    eps_decay_steps_trump: SearchParam | None = None
    gradient_clip: SearchParam | None = None
    batch_size: SearchParam | None = None
    target_update: SearchParam | None = None


class DQNTrainingSearchSpace(BaseModel):
    learn_per_episode: SearchParam | None = None


class DQNNetworkSearchSpace(BaseModel):
    trump: LayersSearchSpace | None = None
    card: LayersSearchSpace | None = None


# ---- PER buffer (shared by DQN and Rainbow) ----
class PERBufferSearchSpace(BaseModel):
    alpha: SearchParam | None = None
    beta_start: SearchParam | None = None


# ---- PPO ----
class PPOAgentSearchSpace(BaseModel):
    lr_actor: SearchParam | None = None
    lr_critic: SearchParam | None = None
    max_grad_norm: SearchParam | None = None
    n_epochs: SearchParam | None = None
    entropy_coef: SearchParam | None = None
    value_coef: SearchParam | None = None
    clip_epsilon: SearchParam | None = None
    gamma: SearchParam | None = None
    gae_lambda: SearchParam | None = None
    rollout_steps: SearchParam | None = None
    mini_batch_size: SearchParam | None = None


class ActorCriticNetworkSearchSpace(BaseModel):
    actor_trump: LayersSearchSpace | None = None
    actor_card: LayersSearchSpace | None = None
    critic: LayersSearchSpace | None = None


# ---- Rainbow ----
class RainbowAgentSearchSpace(BaseModel):
    lr: SearchParam | None = None
    gamma: SearchParam | None = None
    n_step: SearchParam | None = None
    n_atoms: SearchParam | None = None
    target_update: SearchParam | None = None
    gradient_clip: SearchParam | None = None
    batch_size: SearchParam | None = None


class RainbowTrainingSearchSpace(BaseModel):
    learn_per_episode: SearchParam | None = None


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
    replay_buffer: PERBufferSearchSpace = Field(default_factory=PERBufferSearchSpace)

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


class RainbowOptunaConfig(BaseModel):
    """Optuna search config for Rainbow DQN. ``base_config`` points to the base YAML."""

    base_config: str
    study: StudyConfig = Field(default_factory=StudyConfig)
    agent: RainbowAgentSearchSpace = Field(default_factory=RainbowAgentSearchSpace)
    training: RainbowTrainingSearchSpace = Field(
        default_factory=RainbowTrainingSearchSpace
    )
    network: DQNNetworkSearchSpace = Field(default_factory=DQNNetworkSearchSpace)
    replay_buffer: PERBufferSearchSpace = Field(default_factory=PERBufferSearchSpace)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "RainbowOptunaConfig":
        with open(path) as f:
            return cls.model_validate(yaml.safe_load(f))


# ---- AlphaZero ----
class AlphaZeroAgentSearchSpace(BaseModel):
    lr: SearchParam | None = None
    weight_decay: SearchParam | None = None
    gradient_clip: SearchParam | None = None
    batch_size: SearchParam | None = None
    train_steps_per_iter: SearchParam | None = None
    K: SearchParam | None = None
    n_sims: SearchParam | None = None
    c_puct: SearchParam | None = None
    dirichlet_alpha: SearchParam | None = None
    dirichlet_eps: SearchParam | None = None
    temperature_moves: SearchParam | None = None
    games_per_iter: SearchParam | None = None


class AlphaZeroOptunaConfig(BaseModel):
    """Optuna search config for AlphaZero PIMC. ``base_config`` points to the base YAML."""

    base_config: str
    study: StudyConfig = Field(default_factory=StudyConfig)
    agent: AlphaZeroAgentSearchSpace = Field(default_factory=AlphaZeroAgentSearchSpace)
    network: DQNNetworkSearchSpace = Field(default_factory=DQNNetworkSearchSpace)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "AlphaZeroOptunaConfig":
        with open(path) as f:
            return cls.model_validate(yaml.safe_load(f))
