"""
jass/evaluation/tournament.py — Generic tournament runner for any pair of agents.

The tournament seats Team 0 (seats 0 & 2) as the agent under evaluation and
Team 1 (seats 1 & 3) as the opponent. Either side can be any supported agent type.

Supported agent types
---------------------
  random      : uniform random over valid actions
  rule_based  : deterministic heuristic (follow suit → trump → discard)
  dqn         : greedy DQN loaded from a checkpoint (.pt file)
"""

import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from jass.config.tournament import TournamentConfig
from jass.evaluation.evaluation_agents import (
    Agent,
    AlphaZeroPlayer,
    DQNPlayer,
    PIMCAgent,
    PPOPlayer,
    RainbowPlayer,
    RandomAgent,
)
from jass.evaluation.rule_based_agent import RuleBasedAgent
from jass.constant import Phase
from jass.environment.env import JassEnv, SCHIEBEN


def build_agent(
    agent_type: str,
    checkpoint: str | Path | None = None,
    config: str | Path | None = None,
    device: torch.device | None = None,
) -> Agent:
    """Construct an agent from a type string.

    Args:
        agent_type : "random" | "rule_based" | "dqn" | "ppo" | "rainbow" | "pimc" | "az"
        checkpoint : Path to a .pt checkpoint file (required for network agents).
        config     : Optional YAML config path; falls back to the embedded config
                     in the checkpoint when omitted.
        device     : Torch device (defaults to CPU).
    """
    dev = device or torch.device("cpu")
    if agent_type == "random":
        return RandomAgent()
    if agent_type == "rule_based":
        return RuleBasedAgent()
    if agent_type == "pimc":
        return PIMCAgent()
    # Network agents all require a checkpoint
    if checkpoint is None:
        raise ValueError(f"agent_type={agent_type!r} requires a checkpoint path.")
    if agent_type == "dqn":
        return DQNPlayer.load(checkpoint, config, dev)
    if agent_type == "ppo":
        return PPOPlayer.load(checkpoint, config, dev)
    if agent_type == "rainbow":
        return RainbowPlayer.load(checkpoint, config, dev)
    if agent_type == "az":
        return AlphaZeroPlayer.load(checkpoint, config, dev)
    raise ValueError(
        f"Unknown agent type: {agent_type!r}. "
        "Choose: random | rule_based | pimc | dqn | ppo | rainbow | az"
    )


def run_tournament(
    team0_agent: Agent,
    team1_agent: Agent,
    n_games: int,
    team0_label: str,
    team1_label: str,
) -> dict:
    """
    Play n_games between two agents and return summary statistics.

    The statistics will be taken over the perspective of Team 0 (seats 0 & 2),
    which is the agent under evaluation.

    Team 0 (seats 0 & 2) = team0_agent
    Team 1 (seats 1 & 3) = team1_agent

    Returns:
        Dict with keys: win_rate, avg_score_diff, avg_team0_pts, schieben_rate
    """
    seat_agents = {0: team0_agent, 1: team1_agent, 2: team0_agent, 3: team1_agent}
    env = JassEnv()

    # Agents that need direct engine access receive the env reference here.
    for agent in (team0_agent, team1_agent):
        if isinstance(agent, (PIMCAgent, AlphaZeroPlayer)):
            agent.set_env(env)

    wins = 0
    score_diffs = []
    team0_pts = []
    schiebs = 0

    tqdm.write(f"{team0_label} vs {team1_label}")
    for _ in tqdm(range(n_games), unit="game"):
        obs, info = env.reset()
        did_schieb = False
        terminated = False

        while not terminated:
            current = info["current_player"]
            mask = info["action_mask"]
            action = seat_agents[current].select_action(obs, mask)

            if (
                info["phase"] == Phase.TRUMP_0A
                and action == SCHIEBEN
                and current in (0, 2)
            ):
                # If we have a schieben in the team of interest,
                # count it for the final stats.
                did_schieb = True

            obs, _, terminated, _, info = env.step(action)

        scores = env.engine.team_scores
        diff = scores[0] - scores[1]
        score_diffs.append(diff)
        team0_pts.append(scores[0])
        if diff > 0:
            wins += 1
        if did_schieb:
            schiebs += 1
    return {
        "win_rate": wins / n_games,
        "avg_score_diff": sum(score_diffs) / n_games,
        "avg_team0_pts": sum(team0_pts) / n_games,
        "schieben_rate": schiebs / n_games,
        "n_games": n_games,
        "team0": team0_label,
        "team1": team1_label,
    }


def main():
    if len(sys.argv) != 2:
        print("A config path must be given as an argument.")
        sys.exit(1)

    cfg = TournamentConfig.from_yaml(sys.argv[1])

    # Seed everything for reproducibility
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)

    device = torch.device(cfg.device)

    team0 = build_agent(cfg.team0.type, cfg.team0.checkpoint, cfg.team0.config, device)
    team1 = build_agent(cfg.team1.type, cfg.team1.checkpoint, cfg.team1.config, device)

    results = run_tournament(
        team0_agent=team0,
        team1_agent=team1,
        n_games=cfg.games,
        team0_label=cfg.team0.type,
        team1_label=cfg.team1.type,
    )

    # Attach config to results for full reproducibility record
    results["config"] = cfg.model_dump()

    print(f"\n{'=' * 52}")
    print(
        f"Tournament — {results['team0']} vs {results['team1']}  ({results['n_games']} games)"
    )
    print(f"{'=' * 52}")
    print(f"\tWin rate       : {results['win_rate']:.1%}")
    print(f"\tAvg score diff : {results['avg_score_diff']:+.1f} pts")
    print(
        f"\tAvg Team 0 pts : {results['avg_team0_pts']:.1f} pts  (50-50 baseline ≈ 78.5)"
    )
    print(f"\tSchieben rate  : {results['schieben_rate']:.1%}")
    print(f"{'=' * 52}")

    if cfg.save_dir is not None:
        out_dir = Path(cfg.save_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        fname = f"{cfg.team0.type}_vs_{cfg.team1.type}.json"
        out_path = out_dir / fname
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"Results saved to {out_path}")


if __name__ == "__main__":
    main()
