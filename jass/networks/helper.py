from torch import nn

from jass.config.network import HeadConfig


def build_head(
    in_features: int,
    cfg: HeadConfig,
    out_features: int,
) -> nn.Sequential:
    """
    Build an MLP from a HeadConfig.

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
