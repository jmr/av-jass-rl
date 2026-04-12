import torch
from abc import ABC, abstractmethod
import random
from jass.constant import Phase
from jass.networks.q_network import QNetwork
from jass.networks.actor_critic import ActorCritic
from jass.networks.rainbow_q_network import RainbowQNetwork
from jass.config.base import Config
from jass.agents.pimc import PIMC
from jass.environment.env import JassEnv
from pathlib import Path


class Agent(ABC):
    @abstractmethod
    def select_action(self, obs: torch.Tensor, action_mask: torch.Tensor) -> int: ...

    """Select an action given an observation and action mask."""


class RandomAgent(Agent):
    """Picks a uniformly random valid action. No learning, no heuristics."""

    def select_action(self, obs: torch.Tensor, action_mask: torch.Tensor) -> int:
        """Select an action given an observation and action mask."""
        valid = action_mask.nonzero(as_tuple=True)[0].tolist()
        return random.choice(valid)


class PPOPlayer(Agent):
    """Greedy DQN inference from a loaded QNetwork (no ε)."""

    def __init__(self, net: ActorCritic, device: torch.device):
        self.net = net
        self.device = device

    def select_action(self, obs: torch.Tensor, action_mask: torch.Tensor) -> int:
        """Select an action given an observation and action mask."""
        phase = {5: Phase.TRUMP_0A, 4: Phase.TRUMP_0B, 36: Phase.CARD}[
            action_mask.shape[0]
        ]
        with torch.no_grad():
            q = self.net.actor_logits(obs.unsqueeze(0).to(self.device), phase).squeeze(
                0
            )
        q[~action_mask.to(self.device).bool()] = -float("inf")
        return int(q.argmax().item())

    @staticmethod
    def load_ppo_player(
        checkpoint: str | Path,
        config: str | Path | None,
        device: torch.device,
    ) -> "PPOPlayer":
        """Load a PPO checkpoint and return a ready-to-use PPOPlayer."""
        ckpt = torch.load(checkpoint, map_location=device, weights_only=False)

        if config is not None:
            cfg = Config.from_yaml(config)
            net_cfg = cfg.actor_critic_network
        else:
            raw_cfg = ckpt.get("config")
            if raw_cfg is None:
                raise ValueError(
                    f"Checkpoint {checkpoint} has no embedded config. "
                    "Pass --config (or --opponent-config) explicitly."
                )
            net_cfg = Config.model_validate(raw_cfg).actor_critic_network

        net = ActorCritic(net_cfg).to(device)
        net.load_state_dict(ckpt["net"])
        net.eval()
        return PPOPlayer(net, device)


class DQNPlayer(Agent):
    """Greedy DQN inference from a loaded QNetwork (no ε)."""

    def __init__(self, net: QNetwork, device: torch.device):
        self.net = net
        self.device = device

    def select_action(self, obs: torch.Tensor, action_mask: torch.Tensor) -> int:
        """Select an action given an observation and action mask."""
        phase = {5: Phase.TRUMP_0A, 4: Phase.TRUMP_0B, 36: Phase.CARD}[
            action_mask.shape[0]
        ]
        with torch.no_grad():
            q = self.net(obs.unsqueeze(0).to(self.device), phase).squeeze(0)
        q[~action_mask.to(self.device).bool()] = -float("inf")
        return int(q.argmax().item())

    @staticmethod
    def load_dqn_player(
        checkpoint: str | Path,
        config: str | Path | None,
        device: torch.device,
    ) -> "DQNPlayer":
        """Load a DQN checkpoint and return a ready-to-use DQNPlayer."""
        ckpt = torch.load(checkpoint, map_location=device, weights_only=False)

        if config is not None:
            cfg = Config.from_yaml(config)
            net_cfg = cfg.network
        else:
            raw_cfg = ckpt.get("config")
            if raw_cfg is None:
                raise ValueError(
                    f"Checkpoint {checkpoint} has no embedded config. "
                    "Pass --config (or --opponent-config) explicitly."
                )
            net_cfg = Config.model_validate(raw_cfg).network

        net = QNetwork(net_cfg).to(device)
        net.load_state_dict(ckpt["live_net"])
        net.eval()
        return DQNPlayer(net, device)


class RainbowPlayer(Agent):
    """Greedy Rainbow DQN inference (no noise in eval mode)."""

    def __init__(self, net: RainbowQNetwork, device: torch.device):
        self.net = net
        self.device = device

    def select_action(self, obs: torch.Tensor, action_mask: torch.Tensor) -> int:
        phase = {5: Phase.TRUMP_0A, 4: Phase.TRUMP_0B, 36: Phase.CARD}[
            action_mask.shape[0]
        ]
        with torch.no_grad():
            q = self.net.q_values(obs.unsqueeze(0).to(self.device), phase).squeeze(0)
        q[~action_mask.to(self.device).bool()] = -float("inf")
        return int(q.argmax().item())

    @staticmethod
    def load_rainbow_player(
        checkpoint: str | Path,
        config: str | Path | None,
        device: torch.device,
    ) -> "RainbowPlayer":
        ckpt = torch.load(checkpoint, map_location=device, weights_only=False)

        if config is not None:
            cfg = Config.from_yaml(config)
            net_cfg = cfg.network
            agent_cfg = cfg.agent
        else:
            raw_cfg = ckpt.get("config")
            if raw_cfg is None:
                raise ValueError(
                    f"Checkpoint {checkpoint} has no embedded config. "
                    "Pass --config explicitly."
                )
            parsed = Config.model_validate(raw_cfg)
            net_cfg = parsed.network
            agent_cfg = parsed.agent

        net = RainbowQNetwork(
            net_cfg,
            n_atoms=agent_cfg.n_atoms,
            v_min=agent_cfg.v_min,
            v_max=agent_cfg.v_max,
        ).to(device)
        net.load_state_dict(ckpt["live_net"])
        net.eval()
        return RainbowPlayer(net, device)


class PIMCAgent(Agent):
    def __init__(
        self,
        K: int = 20,
        n_sims: int = 50,
        c: float = 1.41,
        n_workers: int | None = None,
    ) -> None:
        """Initialize the PIMC agent.

        Args:
            K: Worlds sampled per decision.
            n_sims: MCTS simulations per world.
            c: UCB1 exploration constant.
            n_workers: Worker processes (defaults to cpu_count).
        """
        self.agent = PIMC(K=K, n_sims=n_sims, c=c, n_workers=n_workers)

    def set_env(self, env: JassEnv) -> None:
        self.agent.env = env

    def select_action(self, obs: torch.Tensor, action_mask: torch.Tensor) -> int:
        """Select an action given an observation and action mask."""
        env = self.agent.env
        if env is None:
            raise ValueError("PIMCAgent requires a reference to the environment.")
        phase = env.phase
        if phase == Phase.CARD:
            return self.agent.card_action(env.engine, env.current_player, action_mask)
        return self.agent.trump_action(
            env.engine, env.current_player, action_mask, phase
        )
