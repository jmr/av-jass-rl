"""
jass/networks/q_network.py — Q-network for DQN (Approach 1).

Architecture: three independent heads, each a small MLP built from a
QNetworkConfig so hidden-layer depth, width, and LayerNorm can all be
changed via the YAML config without touching this file.

The trump heads and the card head are kept completely separate because
they solve fundamentally different problems:
  - Trump heads do hand evaluation with no game history (small input, 5 or 4 outputs).
  - Card head plays from a rich 1681-dim state that includes history, scores, voids.

Usage (inference):
    cfg = QNetworkConfig()          # or loaded from YAML
    net = QNetwork(cfg)
    # trump phase 0a
    q = net.trump_0a(obs_36)        # → (5,)
    # trump phase 0b (after Schieben)
    q = net.trump_0b(obs_37)        # → (4,)
    # card play — mask logits before argmax
    q = net.card(obs_1681)          # → (36,)
    q[~valid_mask.bool()] = -float("inf")
    action = q.argmax().item()
"""

import torch
import torch.nn as nn

from jass.config.network import HeadConfig, QNetworkConfig
from jass.constant import Phase


def _build_head(
    in_features:  int,
    cfg:          HeadConfig,
    out_features: int,
) -> nn.Sequential:
    """
    Build an MLP from a HeadConfig.

    Structure per hidden layer:
        Linear(prev, units)
        [LayerNorm(units)]   ← only when layer_norm=True
        ReLU()

    Followed by a final Linear(last_units, out_features) with no activation
    (Q-values are unbounded).
    """
    layers: list[nn.Module] = []
    prev = in_features
    for layer_cfg in cfg.layers:
        layers.append(nn.Linear(prev, layer_cfg.units))
        if layer_cfg.layer_norm:
            layers.append(nn.LayerNorm(layer_cfg.units))
        layers.append(nn.ReLU())
        prev = layer_cfg.units
    layers.append(nn.Linear(prev, out_features))
    return nn.Sequential(*layers)


class QNetwork(nn.Module):
    """
    Three-headed Q-network for Jass DQN.

    Each head is an independent MLP built from the provided QNetworkConfig;
    they share no weights.

    Fixed input/output dimensions (determined by the game rules):
        trump_0a : (36,)   → (5,)    Q-values for {SPADE, HEART, CLUB, DIAMOND, SCHIEBEN}
        trump_0b : (37,)   → (4,)    Q-values for {SPADE, HEART, CLUB, DIAMOND}
        card     : (1681,) → (36,)   Q-values for each card (invalid ones masked externally)

    Args:
        cfg : QNetworkConfig specifying hidden layers for each head.
              Defaults to the same architecture as the original hardcoded version.
    """

    def __init__(self, cfg: QNetworkConfig):
        super().__init__()

        self.trump_0a = _build_head(36, cfg.trump_0a, 5)
        self.trump_0b = _build_head(37, cfg.trump_0b, 4)
        self.card     = _build_head(1681, cfg.card, 36)

    def forward(self, obs: torch.Tensor, phase: Phase) -> torch.Tensor:
        """
        Route the forward pass to the correct head.

        Args:
            obs   : Observation tensor (unbatched or batched).
            phase : Phase enum value selecting which head to use.

        Returns:
            Q-value tensor shaped to the action space for that phase.
        """
        if phase == Phase.TRUMP_0A:
            return self.trump_0a(obs)
        if phase == Phase.TRUMP_0B:
            return self.trump_0b(obs)
        if phase == Phase.CARD:
            return self.card(obs)
        raise ValueError(f"Unknown phase: {phase!r}")
