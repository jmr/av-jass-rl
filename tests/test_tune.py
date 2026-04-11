"""
tests/test_tune.py — Tests for Optuna config-building in tune.py.

We use optuna.trial.FixedTrial to inject predetermined param values and
verify that the resulting Config has exactly the architecture we expect,
without running any training.

Coverage:
  _build_layers
    - correct number of layers
    - layer properties (units, layer_norm) match sampled values

  _build_dqn_config
    - agent fields (lr, target_update) are overridden
    - training fields (learn_per_episode) are overridden
    - trump/card head layers are rebuilt from the search space
    - fields absent from the search space are left unchanged

  _build_ppo_config
    - all agent fields are overridden
    - each of actor_trump / actor_card / critic is rebuilt
    - fields absent from the search space are left unchanged
"""

import optuna
from optuna.trial import FixedTrial

from jass.config.base import Config
from jass.config.network import HeadConfig, LayerConfig
from jass.config.optuna import (
    CategoricalParam,
    DQNAgentSearchSpace,
    DQNNetworkSearchSpace,
    DQNOptunaConfig,
    DQNTrainingSearchSpace,
    FloatParam,
    IntParam,
    LayersSearchSpace,
    PPOAgentSearchSpace,
    ActorCriticNetworkSearchSpace,
    PPOOptunaConfig,
    StudyConfig,
)
from jass.training.tune import _build_dqn_config, _build_layers, _build_ppo_config


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _dqn_base() -> Config:
    return Config.from_yaml("configs/dqn_per.yaml")


def _ppo_base() -> Config:
    return Config.from_yaml("configs/ppo.yaml")


def _layers_space() -> LayersSearchSpace:
    return LayersSearchSpace(
        n_layers=IntParam(low=1, high=4),
        units=CategoricalParam(choices=[64, 128, 256]),
        layer_norm=CategoricalParam(choices=[True, False]),
    )


# ---------------------------------------------------------------------------
# _build_layers
# ---------------------------------------------------------------------------


class TestBuildLayers:
    def test_layer_count(self):
        space = _layers_space()
        params = {"head.n_layers": 3, "head.units": 128, "head.layer_norm": True}
        layers = _build_layers(FixedTrial(params), "head", space)
        assert len(layers) == 3

    def test_layer_properties(self):
        space = _layers_space()
        params = {"head.n_layers": 2, "head.units": 256, "head.layer_norm": False}
        layers = _build_layers(FixedTrial(params), "head", space)
        for layer in layers:
            assert layer.units == 256
            assert layer.layer_norm is False

    def test_single_layer(self):
        space = _layers_space()
        params = {"head.n_layers": 1, "head.units": 64, "head.layer_norm": True}
        layers = _build_layers(FixedTrial(params), "head", space)
        assert len(layers) == 1
        assert layers[0].units == 64


# ---------------------------------------------------------------------------
# _build_dqn_config
# ---------------------------------------------------------------------------


class TestBuildDQNConfig:
    def _make_optuna_cfg(self, **kwargs) -> DQNOptunaConfig:
        """Minimal DQN optuna config with only the fields specified."""
        return DQNOptunaConfig(
            base_config="configs/dqn_per.yaml",
            study=StudyConfig(storage=None),
            agent=DQNAgentSearchSpace(
                **{k: v for k, v in kwargs.items() if k in ("lr", "target_update")}
            ),
            training=DQNTrainingSearchSpace(
                **{k: v for k, v in kwargs.items() if k in ("learn_per_episode",)}
            ),
            network=DQNNetworkSearchSpace(
                **{k: v for k, v in kwargs.items() if k in ("trump", "card")}
            ),
        )

    def test_lr_override(self):
        optuna_cfg = self._make_optuna_cfg(lr=FloatParam(low=1e-5, high=1e-3, log=True))
        cfg = _build_dqn_config(FixedTrial({"agent.lr": 5e-4}), _dqn_base(), optuna_cfg)
        assert abs(cfg.agent.lr - 5e-4) < 1e-10

    def test_target_update_override(self):
        optuna_cfg = self._make_optuna_cfg(target_update=IntParam(low=100, high=2000))
        cfg = _build_dqn_config(
            FixedTrial({"agent.target_update": 500}), _dqn_base(), optuna_cfg
        )
        assert cfg.agent.target_update == 500

    def test_learn_per_episode_override(self):
        optuna_cfg = self._make_optuna_cfg(learn_per_episode=IntParam(low=1, high=8))
        cfg = _build_dqn_config(
            FixedTrial({"training.learn_per_episode": 6}), _dqn_base(), optuna_cfg
        )
        assert cfg.training.learn_per_episode == 6

    def test_trump_head_rebuilt(self):
        space = _layers_space()
        optuna_cfg = self._make_optuna_cfg(trump=space)
        params = {
            "network.trump.n_layers": 2,
            "network.trump.units": 128,
            "network.trump.layer_norm": True,
        }
        cfg = _build_dqn_config(FixedTrial(params), _dqn_base(), optuna_cfg)
        layers = cfg.network.trump.layers
        assert len(layers) == 2
        assert all(l.units == 128 for l in layers)
        assert all(l.layer_norm is True for l in layers)

    def test_card_head_rebuilt(self):
        space = _layers_space()
        optuna_cfg = self._make_optuna_cfg(card=space)
        params = {
            "network.card.n_layers": 3,
            "network.card.units": 256,
            "network.card.layer_norm": False,
        }
        cfg = _build_dqn_config(FixedTrial(params), _dqn_base(), optuna_cfg)
        layers = cfg.network.card.layers
        assert len(layers) == 3
        assert all(l.units == 256 for l in layers)

    def test_absent_fields_unchanged(self):
        """When a search space field is None, base config value is preserved."""
        base = _dqn_base()
        original_lr = base.agent.lr
        original_trump = base.network.trump.layers

        optuna_cfg = self._make_optuna_cfg()  # no overrides
        cfg = _build_dqn_config(FixedTrial({}), base, optuna_cfg)

        assert cfg.agent.lr == original_lr
        assert cfg.network.trump.layers == original_trump

    def test_multiple_overrides_combined(self):
        """Agent and network overrides can be applied together."""
        space = _layers_space()
        optuna_cfg = self._make_optuna_cfg(
            lr=FloatParam(low=1e-5, high=1e-3, log=True),
            trump=space,
        )
        params = {
            "agent.lr": 1e-4,
            "network.trump.n_layers": 1,
            "network.trump.units": 64,
            "network.trump.layer_norm": False,
        }
        cfg = _build_dqn_config(FixedTrial(params), _dqn_base(), optuna_cfg)
        assert abs(cfg.agent.lr - 1e-4) < 1e-10
        assert len(cfg.network.trump.layers) == 1


# ---------------------------------------------------------------------------
# _build_ppo_config
# ---------------------------------------------------------------------------


class TestBuildPPOConfig:
    def _make_optuna_cfg(
        self, agent_kwargs=None, network_kwargs=None
    ) -> PPOOptunaConfig:
        return PPOOptunaConfig(
            base_config="configs/ppo.yaml",
            study=StudyConfig(storage=None),
            agent=PPOAgentSearchSpace(**(agent_kwargs or {})),
            actor_critic_network=ActorCriticNetworkSearchSpace(
                **(network_kwargs or {})
            ),
        )

    def test_lr_actor_override(self):
        optuna_cfg = self._make_optuna_cfg(
            agent_kwargs={"lr_actor": FloatParam(low=1e-5, high=1e-3, log=True)}
        )
        cfg = _build_ppo_config(
            FixedTrial({"agent.lr_actor": 2e-4}), _ppo_base(), optuna_cfg
        )
        assert abs(cfg.agent.lr_actor - 2e-4) < 1e-10

    def test_clip_epsilon_override(self):
        optuna_cfg = self._make_optuna_cfg(
            agent_kwargs={"clip_epsilon": FloatParam(low=0.1, high=0.4)}
        )
        cfg = _build_ppo_config(
            FixedTrial({"agent.clip_epsilon": 0.3}), _ppo_base(), optuna_cfg
        )
        assert abs(cfg.agent.clip_epsilon - 0.3) < 1e-10

    def test_actor_trump_rebuilt(self):
        space = _layers_space()
        optuna_cfg = self._make_optuna_cfg(network_kwargs={"actor_trump": space})
        params = {
            "network.actor_trump.n_layers": 2,
            "network.actor_trump.units": 64,
            "network.actor_trump.layer_norm": True,
        }
        cfg = _build_ppo_config(FixedTrial(params), _ppo_base(), optuna_cfg)
        layers = cfg.actor_critic_network.actor_trump.layers
        assert len(layers) == 2
        assert all(l.units == 64 for l in layers)

    def test_critic_rebuilt(self):
        space = _layers_space()
        optuna_cfg = self._make_optuna_cfg(network_kwargs={"critic": space})
        params = {
            "network.critic.n_layers": 1,
            "network.critic.units": 256,
            "network.critic.layer_norm": True,
        }
        cfg = _build_ppo_config(FixedTrial(params), _ppo_base(), optuna_cfg)
        layers = cfg.actor_critic_network.critic.layers
        assert len(layers) == 1
        assert layers[0].units == 256

    def test_absent_fields_unchanged(self):
        base = _ppo_base()
        original_lr = base.agent.lr_actor
        original_critic = base.actor_critic_network.critic.layers

        optuna_cfg = self._make_optuna_cfg()
        cfg = _build_ppo_config(FixedTrial({}), base, optuna_cfg)

        assert cfg.agent.lr_actor == original_lr
        assert cfg.actor_critic_network.critic.layers == original_critic

    def test_all_agent_fields(self):
        """Every agent search-space field can be overridden simultaneously."""
        optuna_cfg = self._make_optuna_cfg(
            agent_kwargs={
                "lr_actor": FloatParam(low=1e-5, high=1e-3, log=True),
                "lr_critic": FloatParam(low=1e-5, high=1e-3, log=True),
                "max_grad_norm": FloatParam(low=0.1, high=1.0),
                "n_epochs": IntParam(low=2, high=10),
                "entropy_coef": FloatParam(low=0.0, high=0.05),
                "value_coef": FloatParam(low=0.25, high=1.0),
                "clip_epsilon": FloatParam(low=0.1, high=0.4),
            }
        )
        params = {
            "agent.lr_actor": 3e-4,
            "agent.lr_critic": 1e-4,
            "agent.max_grad_norm": 0.5,
            "agent.n_epochs": 4,
            "agent.entropy_coef": 0.01,
            "agent.value_coef": 0.5,
            "agent.clip_epsilon": 0.2,
        }
        cfg = _build_ppo_config(FixedTrial(params), _ppo_base(), optuna_cfg)
        assert abs(cfg.agent.lr_actor - 3e-4) < 1e-10
        assert abs(cfg.agent.lr_critic - 1e-4) < 1e-10
        assert abs(cfg.agent.max_grad_norm - 0.5) < 1e-10
        assert cfg.agent.n_epochs == 4
        assert abs(cfg.agent.entropy_coef - 0.01) < 1e-10
        assert abs(cfg.agent.value_coef - 0.5) < 1e-10
        assert abs(cfg.agent.clip_epsilon - 0.2) < 1e-10
