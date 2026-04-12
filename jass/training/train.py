"""
jass/training/train.py — Universal training entry point.

Reads a YAML config file, validates it with Pydantic, and dispatches to the
correct training loop based on cfg.agent.type.
"""

import argparse
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

from jass.config.base import Config
from jass.training.train_az import train as train_az
from jass.training.train_dqn import train as train_dqn
from jass.training.train_ppo import train as train_ppo
from jass.training.train_rainbow import train as train_rainbow


def main():
    parser = argparse.ArgumentParser(
        description="Train a Jass RL agent from a YAML config file."
    )
    parser.add_argument(
        "config",
        type=Path,
        help="Path to a YAML config file (e.g. configs/dqn_per.yaml)",
    )
    args = parser.parse_args()

    with Path(args.config).open("r") as f:
        raw = yaml.safe_load(f)

    cfg = Config.model_validate(raw)

    seed = cfg.training.seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

    # Dispatch to the correct training loop
    if cfg.agent.type == "dqn":
        train_dqn(cfg)
    elif cfg.agent.type == "ppo":
        train_ppo(cfg)
    elif cfg.agent.type == "rainbow":
        train_rainbow(cfg)
    elif cfg.agent.type == "az":
        train_az(cfg)
    else:
        sys.exit(f"[train] Unknown agent type: {cfg.agent.type!r}")


if __name__ == "__main__":
    main()
