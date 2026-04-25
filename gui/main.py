#!/usr/bin/env python3
"""
gui/main.py - Entry point for the Jass GUI.

Usage (from project root):
    python -m gui.main
"""

import sys
from pathlib import Path

import pygame
import torch

# ── Ensure project root is on path when run directly ──────────────────────────
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from jass.environment.env import JassEnv
from jass.evaluation.evaluation_agents import (
    Agent,
    RandomAgent,
    DQNPlayer,
    PPOPlayer,
    RainbowPlayer,
    AlphaZeroPlayer,
    PIMCAgent,
)
from jass.evaluation.rule_based_agent import RuleBasedAgent
from gui.config_screen import ConfigScreen
from gui.game_screen import GameScreen


def _build_agent(name: str, ckpt: str | None, env: JassEnv) -> Agent | None:
    """
    Build an agent from its name and optional checkpoint path.
    Returns None if the player is Human.
    Calls set_env() for agents that need environment access (PIMC, AlphaZero).
    """
    device = torch.device("cpu")

    if name == "Human":
        return None
    if name == "Random":
        return RandomAgent()
    if name == "Rule-Based":
        return RuleBasedAgent()
    if name == "PIMC":
        agent = PIMCAgent(K=20, n_sims=50)
        agent.set_env(env)
        return agent
    if name == "DQN":
        agent = DQNPlayer.load(ckpt, config=None, device=device)
        return agent
    if name == "PPO":
        agent = PPOPlayer.load(ckpt, config=None, device=device)
        return agent
    if name == "Rainbow":
        agent = RainbowPlayer.load(ckpt, config=None, device=device)
        return agent
    if name == "AlphaZero":
        agent = AlphaZeroPlayer.load(ckpt, config=None, device=device, K=8, n_sims=50)
        agent.set_env(env)
        return agent

    raise ValueError(f"Unknown agent type: {name!r}")


def main():
    pygame.init()

    # ── Config screen ─────────────────────────────────────────────────────────
    cfg_screen = ConfigScreen()
    configs = cfg_screen.run()  # list[(agent_name, ckpt_path|None, player_name)]

    # ── Validate: only seat 0 can be Human ───────────────────────────────────
    for i, (name, _, _) in enumerate(configs):
        if name == "Human" and i != 0:
            print(f"ERROR: Only Seat 0 can be Human (Seat {i} set to Human).")
            pygame.quit()
            sys.exit(1)

    # ── Build env + agents ────────────────────────────────────────────────────
    env = JassEnv()
    agents: list[Agent | None] = []
    player_names: list[str] = []
    for name, ckpt, pname in configs:
        player_names.append(pname)
        try:
            agents.append(_build_agent(name, ckpt, env))
        except Exception as exc:
            screen = pygame.display.set_mode((900, 200))
            pygame.display.set_caption("Error")
            screen.fill((30, 10, 10))
            f = pygame.font.SysFont("Arial", 16)
            msg = f.render(f"Failed to load agent: {exc}", True, (230, 80, 80))
            screen.blit(msg, (20, 80))
            pygame.display.flip()
            pygame.time.wait(4000)
            pygame.quit()
            sys.exit(1)

    # ── Game screen ───────────────────────────────────────────────────────────
    game = GameScreen(agents, env, player_names=player_names)
    game.run()


if __name__ == "__main__":
    main()
