from typing import Literal

from pydantic import BaseModel


class TrainingConfig(BaseModel):
    """Self-play training loop parameters (agent-type agnostic)."""

    device: Literal["cpu", "cuda", "mps"] = "cpu"
    seed: int = 42

    episodes: int = 10_000_000
    opponent_pool: int = 20  # number of past snapshots to keep in pool
    opponent_update: int = 1_000  # add a new snapshot every N episodes
    log_interval: int = 500  # print metrics every N episodes
    save_interval: int = 5_000  # save checkpoint every N episodes
    checkpoint_dir: str = "checkpoints"
    learn_per_episode: int = 4  # gradient steps per episode (per buffer)
    checkpoint: str | None = None  # path to resume from

    # Vectorized environments
    num_envs: int = 8

    # MLflow
    mlflow_experiment: str = "jass-dqn"
    mlflow_run_name: str | None = None  # auto-generated if None
