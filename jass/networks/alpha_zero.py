"""
jass/networks/alpha_zero.py — AlphaZero-style network for Jass.

Each phase head has a shared MLP trunk that feeds two output streams:

    policy head  → raw logits over actions (masked cross-entropy during training)
    value head   → tanh scalar ∈ [-1, 1]

Value convention: always team-0 advantage = (team0_score - team1_score) / 157.
    Team-0 players (seats 0, 2) want to maximise it.
    Team-1 players (seats 1, 3) want to minimise it.
    This matches the _rollout_value convention in pimc.py and the existing reward
    shaping in env.py, so the two MCTS implementations are drop-in compatible.

forward(obs, phase)            → (policy_logits (B, n_actions), value (B,))
policy_probs(obs, phase, mask) → masked softmax probabilities for MCTS priors
"""

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

from jass.config.network import HeadConfig, QNetworkConfig
from jass.constant import Phase
from jass.networks.helper import _HeadLayer


class _AZHead(nn.Module):
    """Single-phase trunk with separate policy and value output streams.

    The trunk is shared between policy and value so low-level features
    (card strengths, suit lengths) benefit both heads simultaneously.

        trunk  : sequence of _HeadLayer blocks
        policy : Linear(hidden → n_actions)  — raw logits, no activation
        value  : Linear(hidden → 1) → Tanh   — squashed into [-1, 1]
    """

    def __init__(self, in_features: int, cfg: HeadConfig, n_actions: int) -> None:
        super().__init__()
        layers = []
        prev = in_features
        for lc in cfg.layers:
            layers.append(_HeadLayer(prev, lc.units, lc.layer_norm, lc.residual))
            prev = lc.units
        self.trunk = nn.Sequential(*layers)
        self.policy = nn.Linear(prev, n_actions)
        # Single hidden layer before the scalar output keeps the value head
        # expressive without letting it dominate the shared trunk gradients.
        self.value = nn.Sequential(nn.Linear(prev, 1), nn.Tanh())

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(policy_logits (B, n_actions), value (B,))."""
        h = self.trunk(obs)
        return self.policy(h), self.value(h).squeeze(-1)


class AlphaZeroNetwork(nn.Module):
    """Two-headed AlphaZero network for Jass.

    Trump head: obs (37,)   → policy (5,)  + value (1,)
    Card head:  obs (1681,) → policy (36,) + value (1,)

    Args:
        cfg: QNetworkConfig — reuses the same trump/card HeadConfig structure
             as DQN/Rainbow so architecture configs are interchangeable.
    """

    def __init__(self, cfg: QNetworkConfig) -> None:
        super().__init__()
        self.trump = _AZHead(37, cfg.trump, 5)
        self.card = _AZHead(1681, cfg.card, 36)

    def forward(
        self, obs: torch.Tensor, phase: Phase
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (policy_logits (B, n_actions), value (B,))."""
        if phase in (Phase.TRUMP_0A, Phase.TRUMP_0B):
            return self.trump(obs)
        return self.card(obs)

    def policy_probs(
        self, obs: torch.Tensor, phase: Phase, mask: torch.Tensor
    ) -> torch.Tensor:
        """Masked softmax probabilities for MCTS priors: (B, n_actions).

        Illegal actions are set to -inf before softmax so they receive
        probability 0 without disturbing the distribution over legal actions.
        """
        logits, _ = self.forward(obs, phase)
        logits = logits.masked_fill(~mask.bool(), float("-inf"))
        return F.softmax(logits, dim=-1)

    def snapshot(self) -> "AlphaZeroNetwork":
        """Detached deepcopy in eval mode — use for opponent pool.

        .eval() silences any stochastic layers (e.g. Dropout if added later).
        Same rationale as RainbowQNetwork.snapshot().
        """
        net = copy.deepcopy(self)
        net.eval()
        return net
