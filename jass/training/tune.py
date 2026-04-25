"""
jass/training/tune.py — Optuna hyperparameter search for DQN, PPO, and Rainbow.

The script auto-detects the agent type from the ``base_config`` path
referenced inside the optuna YAML, then runs a study where each trial:
    1. Samples hyperparameters from the search space.
    2. Builds a full Config by overriding the base config.
    3. Runs training for ``study.eval_episodes`` episodes.
    4. Evaluates the trained network against a RuleBasedAgent in a
       ``study.eval_games``-game tournament.
    5. Reports win-rate as the objective.

Parallel execution: set ``n_jobs > 1`` in the study config. Each worker
is a subprocess that connects to the shared storage (requires a persistent
storage like SQLite). Workers are spawned with ProcessPoolExecutor and
the main process blocks until all trials are done.

Usage:
    python -m jass.training.tune configs/optuna_dqn.yaml
    python -m jass.training.tune configs/optuna_ppo.yaml
    python -m jass.training.tune configs/optuna_rainbow.yaml
"""

from __future__ import annotations

import math
import random
import sys
from concurrent.futures import ProcessPoolExecutor, wait
from pathlib import Path

import numpy as np
import optuna
import torch
import yaml

from jass.config.base import Config
from jass.config.network import HeadConfig, LayerConfig
from jass.config.optuna import (
    AlphaZeroOptunaConfig,
    CategoricalParam,
    DQNOptunaConfig,
    FloatParam,
    IntParam,
    LayersSearchSpace,
    PERBufferSearchSpace,
    PPOOptunaConfig,
    RainbowOptunaConfig,
    SearchParam,
)
from jass.evaluation.evaluation_agents import (
    AlphaZeroPlayer,
    DQNPlayer,
    PPOPlayer,
    RainbowPlayer,
)
from jass.evaluation.rule_based_agent import RuleBasedAgent
from jass.evaluation.tournament import run_tournament
from jass.training.train_az import train as train_az
from jass.training.train_dqn import train as train_dqn
from jass.training.train_ppo import train as train_ppo
from jass.training.train_rainbow import train as train_rainbow


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _suggest(trial: optuna.Trial, name: str, spec: SearchParam):
    if isinstance(spec, FloatParam):
        return trial.suggest_float(name, spec.low, spec.high, log=spec.log)
    if isinstance(spec, IntParam):
        return trial.suggest_int(name, spec.low, spec.high, step=spec.step)
    if isinstance(spec, CategoricalParam):
        return trial.suggest_categorical(name, spec.choices)
    raise TypeError(f"Unknown search param type: {type(spec)}")


def _build_layers(
    trial: optuna.Trial, prefix: str, space: LayersSearchSpace
) -> list[LayerConfig]:
    n = trial.suggest_int(f"{prefix}.n_layers", space.n_layers.low, space.n_layers.high)
    units = _suggest(trial, f"{prefix}.units", space.units)
    layer_norm = _suggest(trial, f"{prefix}.layer_norm", space.layer_norm)
    residual = (
        _suggest(trial, f"{prefix}.residual", space.residual)
        if space.residual is not None
        else None
    )
    print(
        f"{n} layers, {units} units/layer, layer_norm={layer_norm}, residual={residual}"
    )
    kwargs = {"units": units, "layer_norm": layer_norm}
    if residual is not None:
        kwargs["residual"] = residual
    return [LayerConfig(**kwargs) for _ in range(n)]


def _build_per_buffer_config(
    trial: optuna.Trial, prefix: str, space: PERBufferSearchSpace, base_buf_cfg
):
    """Apply PER buffer overrides to the base replay buffer config."""
    buf_updates: dict = {}
    if space.alpha is not None:
        buf_updates["alpha"] = _suggest(trial, f"{prefix}.alpha", space.alpha)
    if space.beta_start is not None:
        buf_updates["beta_start"] = _suggest(
            trial, f"{prefix}.beta_start", space.beta_start
        )
    if not buf_updates:
        return base_buf_cfg
    return base_buf_cfg.model_copy(update=buf_updates)


def _short_training_cfg(cfg: Config, eval_episodes: int) -> Config:
    """Override episode count and disable checkpointing for a trial run."""
    return cfg.model_copy(
        deep=True,
        update={
            "training": cfg.training.model_copy(
                update={
                    "episodes": eval_episodes,
                    "save_interval": eval_episodes + 1,  # no checkpoints during trial
                    "log_interval": max(eval_episodes // 10, 500),
                    "mlflow_experiment": "optuna-trials",
                }
            )
        },
    )


# ---------------------------------------------------------------------------
# Config builders (pure functions — testable without training)
# ---------------------------------------------------------------------------


def _build_dqn_config(
    trial: optuna.Trial,
    base_cfg: Config,
    optuna_cfg: DQNOptunaConfig,
) -> Config:
    """Apply Optuna-sampled overrides to a DQN Config."""
    cfg = base_cfg.model_copy(deep=True)

    # ---- Agent overrides ----
    agent_updates: dict = {}
    a = optuna_cfg.agent
    for field, key in [
        (a.lr, "lr"),
        (a.gamma, "gamma"),
        (a.eps_end, "eps_end"),
        (a.eps_decay_steps_card, "eps_decay_steps_card"),
        (a.eps_decay_steps_trump, "eps_decay_steps_trump"),
        (a.gradient_clip, "gradient_clip"),
        (a.batch_size, "batch_size"),
        (a.target_update, "target_update"),
    ]:
        if field is not None:
            agent_updates[key] = _suggest(trial, f"agent.{key}", field)
    if agent_updates:
        cfg = cfg.model_copy(
            update={"agent": cfg.agent.model_copy(update=agent_updates)}
        )

    # ---- Training overrides ----
    training_updates: dict = {}
    if optuna_cfg.training.learn_per_episode is not None:
        training_updates["learn_per_episode"] = _suggest(
            trial, "training.learn_per_episode", optuna_cfg.training.learn_per_episode
        )
    if training_updates:
        cfg = cfg.model_copy(
            update={"training": cfg.training.model_copy(update=training_updates)}
        )

    # ---- Replay buffer overrides ----
    cfg = cfg.model_copy(
        update={
            "replay_buffer": _build_per_buffer_config(
                trial, "replay_buffer", optuna_cfg.replay_buffer, cfg.replay_buffer
            )
        }
    )

    # ---- Network overrides ----
    net_space = optuna_cfg.network
    net_cfg = cfg.network
    if net_space.trump is not None:
        net_cfg = net_cfg.model_copy(
            update={
                "trump": HeadConfig(
                    layers=_build_layers(trial, "network.trump", net_space.trump)
                )
            }
        )
        print(net_cfg.trump)
    if net_space.card is not None:
        net_cfg = net_cfg.model_copy(
            update={
                "card": HeadConfig(
                    layers=_build_layers(trial, "network.card", net_space.card)
                )
            }
        )
        print(net_cfg.card)
    return cfg.model_copy(update={"network": net_cfg})


def _build_ppo_config(
    trial: optuna.Trial,
    base_cfg: Config,
    optuna_cfg: PPOOptunaConfig,
) -> Config:
    """Apply Optuna-sampled overrides to a PPO Config."""
    cfg = base_cfg.model_copy(deep=True)

    # ---- Agent overrides ----
    agent_updates: dict = {}
    a = optuna_cfg.agent
    for field, key in [
        (a.lr_actor, "lr_actor"),
        (a.lr_critic, "lr_critic"),
        (a.max_grad_norm, "max_grad_norm"),
        (a.n_epochs, "n_epochs"),
        (a.entropy_coef, "entropy_coef"),
        (a.value_coef, "value_coef"),
        (a.clip_epsilon, "clip_epsilon"),
        (a.gamma, "gamma"),
        (a.gae_lambda, "gae_lambda"),
        (a.rollout_steps, "rollout_steps"),
        (a.mini_batch_size, "mini_batch_size"),
    ]:
        if field is not None:
            agent_updates[key] = _suggest(trial, f"agent.{key}", field)
    if agent_updates:
        cfg = cfg.model_copy(
            update={"agent": cfg.agent.model_copy(update=agent_updates)}
        )

    # ---- Network overrides ----
    net_space = optuna_cfg.actor_critic_network
    net_cfg = cfg.actor_critic_network
    for head_name in ("actor_trump", "actor_card", "critic"):
        head_space = getattr(net_space, head_name)
        if head_space is not None:
            net_cfg = net_cfg.model_copy(
                update={
                    head_name: HeadConfig(
                        layers=_build_layers(trial, f"network.{head_name}", head_space)
                    )
                }
            )
    return cfg.model_copy(update={"actor_critic_network": net_cfg})


# ---------------------------------------------------------------------------
# DQN trial
# ---------------------------------------------------------------------------


def _dqn_objective(
    trial: optuna.Trial,
    base_cfg: Config,
    optuna_cfg: DQNOptunaConfig,
    device: torch.device,
) -> float:
    cfg = _build_dqn_config(trial, base_cfg, optuna_cfg)
    cfg = _short_training_cfg(cfg, optuna_cfg.study.eval_episodes)
    net = train_dqn(cfg)

    player = DQNPlayer(net, device)
    opponent = RuleBasedAgent()
    result = run_tournament(
        player,
        opponent,
        n_games=optuna_cfg.study.eval_games,
        team0_label="dqn",
        team1_label="rule_based",
    )
    return result["win_rate"]


# ---------------------------------------------------------------------------
# Rainbow config builder
# ---------------------------------------------------------------------------


def _build_rainbow_config(
    trial: optuna.Trial,
    base_cfg: Config,
    optuna_cfg: RainbowOptunaConfig,
) -> Config:
    """Apply Optuna-sampled overrides to a Rainbow Config."""
    cfg = base_cfg.model_copy(deep=True)

    # ---- Agent overrides ----
    agent_updates: dict = {}
    a = optuna_cfg.agent
    for field, key in [
        (a.lr, "lr"),
        (a.gamma, "gamma"),
        (a.n_step, "n_step"),
        (a.n_atoms, "n_atoms"),
        (a.target_update, "target_update"),
        (a.gradient_clip, "gradient_clip"),
        (a.batch_size, "batch_size"),
    ]:
        if field is not None:
            agent_updates[key] = _suggest(trial, f"agent.{key}", field)
    if agent_updates:
        cfg = cfg.model_copy(
            update={"agent": cfg.agent.model_copy(update=agent_updates)}
        )

    # ---- Training overrides ----
    training_updates: dict = {}
    if optuna_cfg.training.learn_per_episode is not None:
        training_updates["learn_per_episode"] = _suggest(
            trial, "training.learn_per_episode", optuna_cfg.training.learn_per_episode
        )
    if training_updates:
        cfg = cfg.model_copy(
            update={"training": cfg.training.model_copy(update=training_updates)}
        )

    # ---- Replay buffer overrides ----
    cfg = cfg.model_copy(
        update={
            "replay_buffer": _build_per_buffer_config(
                trial, "replay_buffer", optuna_cfg.replay_buffer, cfg.replay_buffer
            )
        }
    )

    # ---- Network overrides ----
    net_space = optuna_cfg.network
    net_cfg = cfg.network
    if net_space.trump is not None:
        net_cfg = net_cfg.model_copy(
            update={
                "trump": HeadConfig(
                    layers=_build_layers(trial, "network.trump", net_space.trump)
                )
            }
        )
    if net_space.card is not None:
        net_cfg = net_cfg.model_copy(
            update={
                "card": HeadConfig(
                    layers=_build_layers(trial, "network.card", net_space.card)
                )
            }
        )
    return cfg.model_copy(update={"network": net_cfg})


# ---------------------------------------------------------------------------
# AlphaZero config builder
# ---------------------------------------------------------------------------


def _build_az_config(
    trial: optuna.Trial,
    base_cfg: Config,
    optuna_cfg: AlphaZeroOptunaConfig,
) -> Config:
    """Apply Optuna-sampled overrides to an AlphaZero Config."""
    cfg = base_cfg.model_copy(deep=True)

    # ---- Agent overrides ----
    agent_updates: dict = {}
    a = optuna_cfg.agent
    for field, key in [
        (a.lr, "lr"),
        (a.weight_decay, "weight_decay"),
        (a.gradient_clip, "gradient_clip"),
        (a.batch_size, "batch_size"),
        (a.train_steps_per_iter, "train_steps_per_iter"),
        (a.K, "K"),
        (a.n_sims, "n_sims"),
        (a.c_puct, "c_puct"),
        (a.dirichlet_alpha, "dirichlet_alpha"),
        (a.dirichlet_eps, "dirichlet_eps"),
        (a.temperature_moves, "temperature_moves"),
        (a.games_per_iter, "games_per_iter"),
    ]:
        if field is not None:
            agent_updates[key] = _suggest(trial, f"agent.{key}", field)
    if agent_updates:
        cfg = cfg.model_copy(
            update={"agent": cfg.agent.model_copy(update=agent_updates)}
        )

    # ---- Network overrides ----
    net_space = optuna_cfg.network
    net_cfg = cfg.network
    if net_space.trump is not None:
        net_cfg = net_cfg.model_copy(
            update={
                "trump": HeadConfig(
                    layers=_build_layers(trial, "network.trump", net_space.trump)
                )
            }
        )
    if net_space.card is not None:
        net_cfg = net_cfg.model_copy(
            update={
                "card": HeadConfig(
                    layers=_build_layers(trial, "network.card", net_space.card)
                )
            }
        )
    return cfg.model_copy(update={"network": net_cfg})


# ---------------------------------------------------------------------------
# PPO trial
# ---------------------------------------------------------------------------


def _ppo_objective(
    trial: optuna.Trial,
    base_cfg: Config,
    optuna_cfg: PPOOptunaConfig,
    device: torch.device,
) -> float:
    cfg = _build_ppo_config(trial, base_cfg, optuna_cfg)
    cfg = _short_training_cfg(cfg, optuna_cfg.study.eval_episodes)
    net = train_ppo(cfg)

    player = PPOPlayer(net, device)
    opponent = RuleBasedAgent()
    result = run_tournament(
        player,
        opponent,
        n_games=optuna_cfg.study.eval_games,
        team0_label="ppo",
        team1_label="rule_based",
    )
    return result["win_rate"]


# ---------------------------------------------------------------------------
# Rainbow trial
# ---------------------------------------------------------------------------


def _rainbow_objective(
    trial: optuna.Trial,
    base_cfg: Config,
    optuna_cfg: RainbowOptunaConfig,
    device: torch.device,
) -> float:
    cfg = _build_rainbow_config(trial, base_cfg, optuna_cfg)
    cfg = _short_training_cfg(cfg, optuna_cfg.study.eval_episodes)
    net = train_rainbow(cfg)

    player = RainbowPlayer(net, device)
    opponent = RuleBasedAgent()
    result = run_tournament(
        player,
        opponent,
        n_games=optuna_cfg.study.eval_games,
        team0_label="rainbow",
        team1_label="rule_based",
    )
    return result["win_rate"]


# ---------------------------------------------------------------------------
# AlphaZero trial
# ---------------------------------------------------------------------------


def _az_objective(
    trial: optuna.Trial,
    base_cfg: Config,
    optuna_cfg: AlphaZeroOptunaConfig,
    device: torch.device,
) -> float:
    cfg = _build_az_config(trial, base_cfg, optuna_cfg)
    cfg = _short_training_cfg(cfg, optuna_cfg.study.eval_episodes)
    net = train_az(cfg)

    player = AlphaZeroPlayer(
        net,
        device,
        K=cfg.agent.K,
        n_sims=cfg.agent.n_sims,
        c_puct=cfg.agent.c_puct,
    )
    opponent = RuleBasedAgent()
    result = run_tournament(
        player,
        opponent,
        n_games=optuna_cfg.study.eval_games,
        team0_label="az",
        team1_label="rule_based",
    )
    return result["win_rate"]


# ---------------------------------------------------------------------------
# Worker entry point (module-level so it is picklable for ProcessPoolExecutor)
# ---------------------------------------------------------------------------


def _worker_main(optuna_path: str, trials_per_worker: int) -> None:
    """Run one worker that picks up trials from the shared storage."""
    with open(optuna_path) as f:
        raw = yaml.safe_load(f)

    base_cfg_path = Path(raw["base_config"])
    base_cfg = Config.from_yaml(base_cfg_path)
    agent_type = base_cfg.agent.type
    device = torch.device(base_cfg.training.device)

    if agent_type == "dqn":
        optuna_cfg = DQNOptunaConfig.from_yaml(optuna_path)

        def objective(trial):
            return _dqn_objective(trial, base_cfg, optuna_cfg, device)
    elif agent_type == "ppo":
        optuna_cfg = PPOOptunaConfig.from_yaml(optuna_path)

        def objective(trial):
            return _ppo_objective(trial, base_cfg, optuna_cfg, device)
    elif agent_type == "rainbow":
        optuna_cfg = RainbowOptunaConfig.from_yaml(optuna_path)

        def objective(trial):
            return _rainbow_objective(trial, base_cfg, optuna_cfg, device)
    elif agent_type == "az":
        optuna_cfg = AlphaZeroOptunaConfig.from_yaml(optuna_path)

        def objective(trial):
            return _az_objective(trial, base_cfg, optuna_cfg, device)
    else:
        raise ValueError(f"Unsupported agent type for Optuna: {agent_type!r}")

    study_cfg = optuna_cfg.study
    study = optuna.load_study(
        study_name=study_cfg.name,
        storage=study_cfg.storage,
    )
    study.optimize(objective, n_trials=trials_per_worker)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    if len(sys.argv) != 2:
        print("Usage: python -m jass.training.tune <optuna_config.yaml>")
        sys.exit(1)

    optuna_path = str(Path(sys.argv[1]).resolve())

    with open(optuna_path) as f:
        raw = yaml.safe_load(f)

    base_cfg = Config.from_yaml(raw["base_config"])
    agent_type = base_cfg.agent.type

    if agent_type == "dqn":
        optuna_cfg = DQNOptunaConfig.from_yaml(optuna_path)
    elif agent_type == "ppo":
        optuna_cfg = PPOOptunaConfig.from_yaml(optuna_path)
    elif agent_type == "rainbow":
        optuna_cfg = RainbowOptunaConfig.from_yaml(optuna_path)
    elif agent_type == "az":
        optuna_cfg = AlphaZeroOptunaConfig.from_yaml(optuna_path)
    else:
        raise ValueError(f"Unsupported agent type for Optuna: {agent_type!r}")

    study_cfg = optuna_cfg.study
    random.seed(base_cfg.training.seed)
    np.random.seed(base_cfg.training.seed)
    torch.manual_seed(base_cfg.training.seed)

    # Create (or resume) the study up front so workers can connect to it.
    study = optuna.create_study(
        study_name=study_cfg.name,
        direction=study_cfg.direction,
        storage=study_cfg.storage,
        load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=base_cfg.training.seed),
    )

    n_jobs = study_cfg.n_jobs

    # Spawn n_jobs workers; each connects to the shared storage and
    # pulls trials until the study reaches n_trials total.
    trials_per_worker = math.ceil(study_cfg.n_trials / n_jobs)
    with ProcessPoolExecutor(max_workers=n_jobs) as pool:
        futures = [
            pool.submit(_worker_main, optuna_path, trials_per_worker)
            for _ in range(n_jobs)
        ]
        wait(futures)
        for f in futures:
            f.result()  # re-raise any worker exception

    # Reload study to get final best trial (workers may have added trials).
    study = optuna.load_study(study_name=study_cfg.name, storage=study_cfg.storage)
    best = study.best_trial

    # Reconstruct the best config and save it.
    from optuna.trial import FixedTrial

    fixed_trial = FixedTrial(best.params)
    if agent_type == "dqn":
        best_cfg = _build_dqn_config(fixed_trial, base_cfg, optuna_cfg)
    elif agent_type == "ppo":
        best_cfg = _build_ppo_config(fixed_trial, base_cfg, optuna_cfg)
    elif agent_type == "rainbow":
        best_cfg = _build_rainbow_config(fixed_trial, base_cfg, optuna_cfg)
    else:
        best_cfg = _build_az_config(fixed_trial, base_cfg, optuna_cfg)

    out_dir = Path("results") / study_cfg.name
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "config.yaml"
    with open(out_path, "w") as f:
        yaml.dump(best_cfg.model_dump(), f, default_flow_style=False, sort_keys=False)

    print(f"\nBest trial #{best.number}  value={best.value:.4f}")
    print(f"Best config saved → {out_path}")
    print("Starting final training with best hyperparameters on full schedule...")

    # best_cfg is built from base_cfg (full episodes/save_interval/log_interval),
    # not from _short_training_cfg, so the training schedule is already correct.
    # We only override the checkpoint dir and mlflow identifiers so the final run
    # is clearly separated from trial artefacts.
    final_cfg = best_cfg.model_copy(
        update={
            "training": best_cfg.training.model_copy(
                update={
                    "checkpoint_dir": str(out_dir / "checkpoints"),
                    "mlflow_experiment": f"{study_cfg.name}-final",
                    "mlflow_run_name": f"best-trial-{best.number}",
                }
            )
        }
    )

    if agent_type == "dqn":
        train_dqn(final_cfg)
    elif agent_type == "ppo":
        train_ppo(final_cfg)
    elif agent_type == "rainbow":
        train_rainbow(final_cfg)
    else:
        train_az(final_cfg)


if __name__ == "__main__":
    main()
