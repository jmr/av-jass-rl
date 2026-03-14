"""
jass/training/train.py — Universal training entry point.

Reads a YAML config file, validates it with Pydantic, and dispatches to the
correct training loop based on cfg.agent.type.
"""

import argparse
import sys
from pathlib import Path
import yaml
from jass.training.train_dqn import train as train_dqn

from jass.config.base import Config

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

    # Dispatch to the correct training loop
    if cfg.agent.type == "dqn":
        train_dqn(cfg)
    else:
        sys.exit(f"[train] Unknown agent type: {cfg.agent.type!r}")


if __name__ == "__main__":
    main()
