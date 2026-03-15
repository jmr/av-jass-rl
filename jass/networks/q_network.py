"""
jass/networks/q_network.py — Q-network for DQN.

Architecture: two independent heads built from QNetworkConfig so hidden-layer
depth, width, and LayerNorm can all be changed via the YAML config.

The trump head and the card head are kept separate because they solve
fundamentally different problems:
  - Trump head: hand evaluation (37-dim input, 5 outputs).
    Shared by TRUMP_0A (schieben_flag=0) and TRUMP_0B (schieben_flag=1).
    The schieben flag encodes whether the choice is free or forced.
  - Card head: full game-state reasoning (1681-dim input, 36 outputs).

Usage (inference):
    cfg = QNetworkConfig()
    net = QNetwork(cfg)
    # trump phase 0a — schieben_flag=0 appended by env
    q = net.trump(obs_37)        # → (5,)  mask action 4 externally if needed
    # trump phase 0b — schieben_flag=1 appended by env; SCHIEBEN masked externally
    q = net.trump(obs_37)        # → (5,)
    # card play
    q = net.card(obs_1681)       # → (36,)
    q[~valid_mask.bool()] = -float("inf")
    action = q.argmax().item()
"""

import torch
import torch.nn as nn

from jass.config.network import HeadConfig, QNetworkConfig
from jass.constant import Phase


def _build_head(
    in_features: int,
    cfg: HeadConfig,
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
    Two-headed Q-network for Jass DQN.

    Each head is an independent MLP built from the provided QNetworkConfig;
    they share no weights.

    Fixed input/output dimensions (determined by the game rules):
        trump : (37,)   → (5,)    Q-values for {SPADE, HEART, CLUB, DIAMOND, SCHIEBEN}
                                   Shared by TRUMP_0A and TRUMP_0B.
                                   In TRUMP_0B, SCHIEBEN is masked externally.
        card  : (1681,) → (36,)   Q-values for each card (invalid ones masked externally)

    Args:
        cfg : QNetworkConfig specifying hidden layers for each head.
    """

    def __init__(self, cfg: QNetworkConfig):
        super().__init__()

        self.trump = _build_head(37, cfg.trump, 5)
        self.card = _build_head(1681, cfg.card, 36)

    def forward(self, obs: torch.Tensor, phase: Phase) -> torch.Tensor:
        """
        Route the forward pass to the correct head.

        Both TRUMP_0A and TRUMP_0B use the shared trump head.
        The schieben_flag (last dim of obs) encodes the situation:
            0.0 → initial choice (SCHIEBEN is a valid action in the mask)
            1.0 → forced choice after partner passed (SCHIEBEN masked to -inf)

        Args:
            obs   : Observation tensor (unbatched or batched).
            phase : Phase enum value selecting which head to use.

        Returns:
            Q-value tensor shaped to the action space for that phase.
        """
        if phase in (Phase.TRUMP_0A, Phase.TRUMP_0B):
            return self.trump(obs)
        if phase == Phase.CARD:
            return self.card(obs)
        raise ValueError(f"Unknown phase: {phase!r}")
