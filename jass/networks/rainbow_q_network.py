"""
jass/networks/rainbow_q_network.py — Distributional dueling noisy Q-network.

Each head combines three Rainbow components:
  - NoisyLinear layers throughout  → exploration without ε-greedy
  - Dueling streams (V + A)        → separate state-value and advantage estimates
  - C51 atoms                      → output is a log-softmax distribution over n_atoms

forward() returns log-probs of shape (B, n_actions, n_atoms).
q_values() collapses to expected Q-values for action selection.
"""

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

from torchrl.modules import NoisyLinear

from jass.config.network import HeadConfig, QNetworkConfig
from jass.constant import Phase
from jass.networks.helper import _HeadLayer


class _DuelingHead(nn.Module):
    """Single-phase dueling + noisy head for C51.

    All linear layers (hidden and output streams) use NoisyLinear so that
    exploration noise propagates through the full feature representation.
    """

    def __init__(
        self,
        in_features: int,
        cfg: HeadConfig,
        n_actions: int,
        n_atoms: int,
    ) -> None:
        super().__init__()
        self.n_actions = n_actions
        self.n_atoms = n_atoms

        hidden: list[_HeadLayer] = []
        prev = in_features
        for lc in cfg.layers:
            hidden.append(
                _HeadLayer(prev, lc.units, lc.layer_norm, lc.residual, noisy=True)
            )
            prev = lc.units
        self.hidden = nn.Sequential(*hidden)

        self.value_stream = NoisyLinear(prev, n_atoms, std_init=0.5)
        self.advantage_stream = NoisyLinear(prev, n_actions * n_atoms, std_init=0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Log-probability distributions: (B, n_actions, n_atoms)."""
        x = self.hidden(x)  # (B, hidden_dim)
        # Here we are directly computing the distributional outputs for the value and advantage streams.
        value = self.value_stream(x)  # (B, n_atoms)
        advantage = self.advantage_stream(x).view(
            -1, self.n_actions, self.n_atoms
        )  # (B, n_actions, n_atoms)

        # Dueling combination (per atom)
        q = value.unsqueeze(1) + advantage - advantage.mean(dim=1, keepdim=True)
        # return the log-probs for numerical stability in the computation
        # of the cross-entropy loss.
        return F.log_softmax(q, dim=-1)

    def reset_noise(self) -> None:
        """Reset noise in all NoisyLinear layers."""
        for layer in self.hidden:
            layer.reset_noise()
        self.value_stream.reset_noise()
        self.advantage_stream.reset_noise()


class RainbowQNetwork(nn.Module):
    """Two-headed Rainbow Q-network for Jass.

    Trump head: (37,)   → (5,  n_atoms) log-prob distributions
    Card head:  (1681,) → (36, n_atoms) log-prob distributions

    Args:
        cfg    : QNetworkConfig specifying hidden layers.
        n_atoms: Number of C51 support atoms.
        v_min  : Minimum support value.
        v_max  : Maximum support value.
    """

    def __init__(
        self,
        cfg: QNetworkConfig,
        n_atoms: int = 51,
        v_min: float = -1.5,
        v_max: float = 1.5,
    ) -> None:
        super().__init__()
        self.n_atoms = n_atoms
        self.register_buffer("z", torch.linspace(v_min, v_max, n_atoms))

        self.trump = _DuelingHead(37, cfg.trump, 5, n_atoms)
        self.card = _DuelingHead(1681, cfg.card, 36, n_atoms)

    def forward(self, obs: torch.Tensor, phase: Phase) -> torch.Tensor:
        """Log-prob distributions: (B, n_actions, n_atoms)."""
        if phase in (Phase.TRUMP_0A, Phase.TRUMP_0B):
            return self.trump(obs)
        return self.card(obs)

    def q_values(self, obs: torch.Tensor, phase: Phase) -> torch.Tensor:
        """Expected Q-values for greedy action selection: (B, n_actions).

        We compute the expected q-values for the greedy action selection by exponentiating the log-prob distributions
        and multiplying by the support values (self.z), then summing over the atoms dimension.
        """
        # The forward pass returns log-probs, so we exponentiate
        # to get probabilities before multiplying by the support
        # The output has shape (B, n_actions)
        return (self.forward(obs, phase).exp() * self.z.view(1, 1, -1)).sum(-1)

    def reset_noise(self) -> None:
        self.trump.reset_noise()
        self.card.reset_noise()

    def snapshot(self) -> "RainbowQNetwork":
        """Detached deepcopy in eval mode — use for opponent pool.

        .eval() is what silences NoisyLinear: in eval mode NoisyLinear drops
        the ε term and uses only μ_w / μ_b (the deterministic mean weights).
        This is independent of torch.no_grad() — grad context only controls
        whether a computation graph is built; the training flag controls
        stochastic behaviour (noise, dropout, batchnorm).  A network left in
        train mode would still sample fresh noise on every forward pass even
        inside a no_grad block.
        """
        net = copy.deepcopy(self)
        net.eval()
        return net
