import torch
from abc import ABC, abstractmethod
import random
from jass.constant import Phase
from jass.networks.q_network import QNetwork
from jass.config.base import Config
from pathlib import Path


class Agent(ABC):
    @abstractmethod
    def select_action(self, obs: torch.Tensor, action_mask: torch.Tensor) -> int: ...


class RandomAgent(Agent):
    """Picks a uniformly random valid action. No learning, no heuristics."""

    def select_action(self, obs: torch.Tensor, action_mask: torch.Tensor) -> int:
        valid = action_mask.nonzero(as_tuple=True)[0].tolist()
        return random.choice(valid)


class DQNPlayer(Agent):
    """Greedy DQN inference from a loaded QNetwork (no ε)."""

    def __init__(self, net: QNetwork, device: torch.device):
        self.net = net
        self.device = device

    def select_action(self, obs: torch.Tensor, action_mask: torch.Tensor) -> int:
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
