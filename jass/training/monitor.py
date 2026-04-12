"""
jass/training/monitor.py — Training monitor for self-play loops.

TrainingMonitor centralises the four bookkeeping concerns that are identical
across every training variant:

  1. Episode statistics  — win rate, score diff, trump distribution, schieben.
  2. Loss tracking       — per-phase mean loss since the last log flush.
  3. Progress bar        — tqdm bar update and loss postfix.
  4. Interval checking   — whether to log metrics or save a checkpoint this
                           iteration.

Usage (DQN / Rainbow):
    monitor = TrainingMonitor(train_cfg, total_episodes=train_cfg.episodes)

    # inside the training loop:
    for i in ...:
        if terminated:
            monitor.record_episode(score_diff, scores[0], did_schieb[i], trump)

    for ph in (Phase.TRUMP_0A, Phase.CARD):
        loss = agent.learn(ph)
        if loss is not None:
            monitor.record_loss(str(ph), loss)

    monitor.update_bar(newly_completed)

    if monitor.should_log(completed_episodes, newly_completed):
        monitor.flush_metrics(step=completed_episodes)

    if monitor.should_save(completed_episodes, newly_completed):
        ... save checkpoint ...

    monitor.close()   # at the end of the training loop

Usage (PPO — episode stats come from the RolloutCollector):
    if monitor.should_log(completed_episodes, newly_completed):
        monitor.flush_metrics(
            step=completed_episodes,
            extra=collector.episode_stats(),
        )
"""

from __future__ import annotations

from collections import defaultdict

import mlflow
from tqdm import tqdm

from jass.config.training import TrainingConfig
from jass.training.utils import crossed_interval


class TrainingMonitor:
    """Centralised bookkeeping for self-play training loops.

    Args:
        cfg             : TrainingConfig (log_interval, save_interval).
        total_episodes  : Target episode count — sets the tqdm bar total.
        initial_episode : Episode to start counting from (resume support).
    """

    def __init__(
        self,
        cfg: TrainingConfig,
        total_episodes: int,
        initial_episode: int = 0,
    ) -> None:
        self._cfg = cfg

        # Episode-level accumulators
        self._score_diffs: list[float] = []
        self._team0_points: list[float] = []
        self._wins: list[float] = []
        self._schiebs: list[float] = []
        self._trumps: list[int] = []

        # Loss accumulators keyed by phase string (e.g. "Phase.CARD")
        self._losses: dict[str, list[float]] = defaultdict(list)

        self._pbar = tqdm(
            total=total_episodes,
            initial=initial_episode,
            desc="Training",
            unit="ep",
            dynamic_ncols=True,
        )

    # ------------------------------------------------------------------
    # Episode recording
    # ------------------------------------------------------------------

    def record_episode(
        self,
        score_diff: float,
        team0_points: float,
        did_schieb: bool,
        trump: int,
    ) -> None:
        """Record the outcome of one completed episode."""
        self._wins.append(1.0 if score_diff > 0 else 0.0)
        self._score_diffs.append(score_diff)
        self._team0_points.append(team0_points)
        self._schiebs.append(1.0 if did_schieb else 0.0)
        self._trumps.append(trump)

    # ------------------------------------------------------------------
    # Loss recording
    # ------------------------------------------------------------------

    def record_loss(self, key: str, loss: float) -> None:
        """Append a loss value for phase *key* (e.g. ``str(Phase.CARD)``)."""
        self._losses[key].append(loss)

    # ------------------------------------------------------------------
    # Interval checks
    # ------------------------------------------------------------------

    def should_log(self, completed: int, newly_completed: int) -> bool:
        """True if a log boundary was crossed this iteration."""
        return crossed_interval(completed, newly_completed, self._cfg.log_interval)

    def should_save(self, completed: int, newly_completed: int) -> bool:
        """True if a checkpoint boundary was crossed this iteration."""
        return crossed_interval(completed, newly_completed, self._cfg.save_interval)

    # ------------------------------------------------------------------
    # Progress bar
    # ------------------------------------------------------------------

    def update_bar(self, newly_completed: int) -> None:
        """Advance the tqdm bar and refresh the loss postfix."""
        self._pbar.update(newly_completed)
        self._pbar.set_postfix(
            {k: f"{sum(v) / len(v):.4f}" for k, v in sorted(self._losses.items()) if v},
            refresh=False,
        )

    # ------------------------------------------------------------------
    # Metrics flushing
    # ------------------------------------------------------------------

    def episode_metrics(self) -> dict[str, float]:
        """Compute episode-level metrics from accumulated data.

        Returns an empty dict if no episodes have been recorded since the
        last flush (e.g. when the PPO RolloutCollector owns episode stats).
        """
        if not self._wins:
            return {}
        n = len(self._wins)
        metrics: dict[str, float] = {
            "win_rate": sum(self._wins) / n,
            "avg_score_diff": sum(self._score_diffs) / n,
            "avg_team0_points": sum(self._team0_points) / n,
            "schieben_rate": sum(self._schiebs) / n,
        }
        for suit in range(4):
            metrics[f"trump_rate_{suit}"] = self._trumps.count(suit) / n
        return metrics

    def loss_metrics(self) -> dict[str, float]:
        """Compute mean loss since the last flush for each recorded phase."""
        return {f"loss/{k}": sum(v) / len(v) for k, v in self._losses.items() if v}

    def flush_metrics(
        self,
        step: int,
        extra: dict[str, float] | None = None,
    ) -> None:
        """Log all accumulated metrics to MLflow and clear accumulators.

        Args:
            step  : MLflow step value (typically ``completed_episodes``).
            extra : Additional metrics to merge in — use this to pass episode
                    stats from an external source (e.g. PPO's RolloutCollector).
        """
        metrics: dict[str, float] = {
            **self.episode_metrics(),
            **self.loss_metrics(),
        }
        if extra:
            metrics.update(extra)
        if metrics:
            mlflow.log_metrics(metrics, step=step)
        self._clear_accumulators()

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Close the tqdm bar. Call once at the end of the training loop."""
        self._pbar.close()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _clear_accumulators(self) -> None:
        self._score_diffs.clear()
        self._team0_points.clear()
        self._wins.clear()
        self._schiebs.clear()
        self._trumps.clear()
        self._losses.clear()
