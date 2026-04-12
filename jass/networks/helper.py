"""
jass/networks/helper.py — Reusable building blocks for DQN and PPO networks.

Public API
----------
build_head(in_features, cfg, out_features)   MLP head with optional residual layers.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchrl.modules import NoisyLinear

from jass.config.network import HeadConfig


class _HeadLayer(nn.Module):
    """Single MLP layer with optional LayerNorm and residual connection.

    When ``residual=True`` and ``in_features != out_features``, a bias-free
    linear projection is inserted on the skip path so dimensions match.

        h      = ReLU((LayerNorm ∘ Linear)(x))
        output = h + proj(x)   if residual else h

    When ``noisy=True`` the main linear is replaced with NoisyLinear (Rainbow).
    The skip projection is always a plain linear (it carries no action signal).
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        layer_norm: bool,
        residual: bool,
        noisy: bool = False,
    ) -> None:
        super().__init__()
        self.linear = (
            NoisyLinear(in_features, out_features, std_init=0.5)
            if noisy
            else nn.Linear(in_features, out_features)
        )
        self._noisy = noisy
        self.norm = nn.LayerNorm(out_features) if layer_norm else nn.Identity()
        self.residual = residual
        self.skip_proj = (
            nn.Linear(in_features, out_features, bias=False)
            if (residual and in_features != out_features)
            else None
        )

    def reset_noise(self) -> None:
        if self._noisy:
            self.linear.reset_noise()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.norm(self.linear(x)))
        if self.residual:
            skip = self.skip_proj(x) if self.skip_proj is not None else x
            h = h + skip
        return h


class _Head(nn.Module):
    """MLP: sequence of ``_HeadLayer`` → output linear (no activation).

    Args:
        in_features  : Raw observation dimension.
        cfg          : HeadConfig listing the hidden layers.
        out_features : Action-space size (5, 36, or 1).
    """

    def __init__(self, in_features: int, cfg: HeadConfig, out_features: int) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        prev = in_features
        for lc in cfg.layers:
            layers.append(_HeadLayer(prev, lc.units, lc.layer_norm, lc.residual))
            prev = lc.units
        self.layers = nn.ModuleList(layers)
        self.output = nn.Linear(prev, out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return self.output(x)


def build_head(in_features: int, cfg: HeadConfig, out_features: int) -> _Head:
    """Build a ``_Head`` MLP from a ``HeadConfig``."""
    return _Head(in_features, cfg, out_features)
