import random
from abc import ABC, abstractmethod
from pathlib import Path

import torch
import torch.nn as nn

from jass.agents.az_pimc import AlphaZeroPIMC
from jass.agents.pimc import PIMC
from jass.config.base import Config
from jass.constant import Phase
from jass.environment.env import JassEnv
from jass.networks.actor_critic import ActorCritic
from jass.networks.alpha_zero import AlphaZeroNetwork
from jass.networks.q_network import QNetwork
from jass.networks.rainbow_q_network import RainbowQNetwork


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _phase_from_mask(action_mask: torch.Tensor) -> Phase:
    """Infer the current phase from the action mask dimension."""
    return {5: Phase.TRUMP_0A, 4: Phase.TRUMP_0B, 36: Phase.CARD}[
        action_mask.shape[0]
    ]


def _load_config(ckpt: dict, config_path: str | Path | None) -> Config:
    """Return a Config from a YAML file or from the checkpoint's embedded config.

    Raises ValueError if neither source is available.
    """
    if config_path is not None:
        return Config.from_yaml(config_path)
    raw_cfg = ckpt.get("config")
    if raw_cfg is None:
        raise ValueError(
            "Checkpoint has no embedded config. Pass --config explicitly."
        )
    return Config.model_validate(raw_cfg)


# ---------------------------------------------------------------------------
# Base classes
# ---------------------------------------------------------------------------


class Agent(ABC):
    @abstractmethod
    def select_action(self, obs: torch.Tensor, action_mask: torch.Tensor) -> int: ...

    """Select an action given an observation and action mask."""


class _NetworkPlayer(Agent):
    """Base for agents that select the greedy action from masked Q-value logits.

    Subclasses implement _q_values() to compute per-action scores; this class
    handles phase detection, illegal-action masking, and argmax uniformly.
    """

    def __init__(self, net: nn.Module, device: torch.device) -> None:
        self.net = net
        self.device = device

    def _q_values(self, obs: torch.Tensor, phase: Phase) -> torch.Tensor:
        """Per-action scores (B=1, n_actions) for the given phase. Override in subclasses."""
        raise NotImplementedError

    def select_action(self, obs: torch.Tensor, action_mask: torch.Tensor) -> int:
        phase = _phase_from_mask(action_mask)
        with torch.no_grad():
            q = self._q_values(obs.unsqueeze(0).to(self.device), phase).squeeze(0)
        q[~action_mask.to(self.device).bool()] = -float("inf")
        return int(q.argmax().item())


# ---------------------------------------------------------------------------
# Concrete network players
# ---------------------------------------------------------------------------


class RandomAgent(Agent):
    """Picks a uniformly random valid action. No learning, no heuristics."""

    def select_action(self, obs: torch.Tensor, action_mask: torch.Tensor) -> int:
        valid = action_mask.nonzero(as_tuple=True)[0].tolist()
        return random.choice(valid)


class DQNPlayer(_NetworkPlayer):
    """Greedy DQN inference (no ε)."""

    def _q_values(self, obs: torch.Tensor, phase: Phase) -> torch.Tensor:
        return self.net(obs, phase)

    @staticmethod
    def load(
        checkpoint: str | Path,
        config: str | Path | None,
        device: torch.device,
    ) -> "DQNPlayer":
        ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
        cfg = _load_config(ckpt, config)
        net = QNetwork(cfg.network).to(device)
        net.load_state_dict(ckpt["live_net"])
        net.eval()
        return DQNPlayer(net, device)


class PPOPlayer(_NetworkPlayer):
    """Greedy PPO actor inference."""

    def _q_values(self, obs: torch.Tensor, phase: Phase) -> torch.Tensor:
        return self.net.actor_logits(obs, phase)

    @staticmethod
    def load(
        checkpoint: str | Path,
        config: str | Path | None,
        device: torch.device,
    ) -> "PPOPlayer":
        ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
        cfg = _load_config(ckpt, config)
        net = ActorCritic(cfg.actor_critic_network).to(device)
        net.load_state_dict(ckpt["net"])
        net.eval()
        return PPOPlayer(net, device)


class RainbowPlayer(_NetworkPlayer):
    """Greedy Rainbow DQN inference (no noise — eval mode silences NoisyLinear)."""

    def _q_values(self, obs: torch.Tensor, phase: Phase) -> torch.Tensor:
        return self.net.q_values(obs, phase)

    @staticmethod
    def load(
        checkpoint: str | Path,
        config: str | Path | None,
        device: torch.device,
    ) -> "RainbowPlayer":
        ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
        cfg = _load_config(ckpt, config)
        net = RainbowQNetwork(
            cfg.network,
            n_atoms=cfg.agent.n_atoms,
            v_min=cfg.agent.v_min,
            v_max=cfg.agent.v_max,
        ).to(device)
        net.load_state_dict(ckpt["live_net"])
        net.eval()
        return RainbowPlayer(net, device)


# ---------------------------------------------------------------------------
# Agents that need env access (PIMC-based)
# ---------------------------------------------------------------------------


class AlphaZeroPlayer(Agent):
    """AlphaZero PIMC player for evaluation tournaments.

    Uses AlphaZeroPIMC with temperature=0 (argmax — no exploration).
    The env reference is injected by run_tournament via set_env().
    """

    def __init__(
        self,
        net: AlphaZeroNetwork,
        device: torch.device,
        K: int = 8,
        n_sims: int = 100,
        c_puct: float = 1.0,
    ) -> None:
        self.net = net
        self.device = device
        self.K = K
        self.n_sims = n_sims
        self.c_puct = c_puct
        self._agent: AlphaZeroPIMC | None = None

    def set_env(self, env: JassEnv) -> None:
        self._agent = AlphaZeroPIMC(
            net=self.net,
            env=env,
            K=self.K,
            n_sims=self.n_sims,
            c=self.c_puct,
            device=self.device,
        )

    def select_action(self, obs: torch.Tensor, action_mask: torch.Tensor) -> int:
        if self._agent is None:
            raise ValueError("AlphaZeroPlayer requires set_env() before use.")
        phase = self._agent.env.phase
        _pi, action = self._agent.get_policy(obs, action_mask, phase)
        return action

    @staticmethod
    def load(
        checkpoint: str | Path,
        config: str | Path | None,
        device: torch.device,
        K: int = 8,
        n_sims: int = 100,
    ) -> "AlphaZeroPlayer":
        ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
        cfg = _load_config(ckpt, config)
        net = AlphaZeroNetwork(cfg.network).to(device)
        net.load_state_dict(ckpt["net"])
        net.eval()
        return AlphaZeroPlayer(net, device, K=K, n_sims=n_sims)


class PIMCAgent(Agent):
    """Plain PIMC agent (UCB1 MCTS + random rollouts, no network)."""

    def __init__(
        self,
        K: int = 20,
        n_sims: int = 50,
        c: float = 1.41,
        n_workers: int | None = None,
    ) -> None:
        self.agent = PIMC(K=K, n_sims=n_sims, c=c, n_workers=n_workers)

    def set_env(self, env: JassEnv) -> None:
        self.agent.env = env

    def select_action(self, obs: torch.Tensor, action_mask: torch.Tensor) -> int:
        env = self.agent.env
        if env is None:
            raise ValueError("PIMCAgent requires a reference to the environment.")
        phase = env.phase
        if phase == Phase.CARD:
            return self.agent.card_action(env.engine, env.current_player, action_mask)
        return self.agent.trump_action(
            env.engine, env.current_player, action_mask, phase
        )
