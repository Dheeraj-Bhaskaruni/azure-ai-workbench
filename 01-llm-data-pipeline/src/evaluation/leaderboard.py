"""Model comparison leaderboard with statistical significance testing."""

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.config.logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class ComparisonResult:
    """Result of comparing two models."""

    model_a: str
    model_b: str
    metric: str
    score_a: float
    score_b: float
    difference: float
    p_value: float
    significant: bool


class Leaderboard:
    """Model comparison leaderboard with ranking and significance testing."""

    def __init__(self) -> None:
        self._results: dict[str, dict[str, float]] = {}
        self._per_sample: dict[str, dict[str, list[float]]] = {}

    def add_model_results(
        self,
        model_name: str,
        metrics: dict[str, float],
        per_sample_scores: dict[str, list[float]] | None = None,
    ) -> None:
        """Add evaluation results for a model."""
        self._results[model_name] = metrics
        if per_sample_scores:
            self._per_sample[model_name] = per_sample_scores
        logger.info("model_added", model=model_name, metrics=metrics)

    def rank_models(self, metric: str, ascending: bool = False) -> list[tuple[str, float]]:
        """Rank models by a specific metric."""
        ranked = [
            (name, scores.get(metric, 0.0))
            for name, scores in self._results.items()
        ]
        ranked.sort(key=lambda x: x[1], reverse=not ascending)
        return ranked

    def compare_pair(
        self,
        model_a: str,
        model_b: str,
        metric: str,
        n_bootstrap: int = 1000,
        alpha: float = 0.05,
    ) -> ComparisonResult:
        """Compare two models with bootstrap significance test."""
        score_a = self._results[model_a][metric]
        score_b = self._results[model_b][metric]
        difference = score_a - score_b

        p_value = 1.0
        if model_a in self._per_sample and model_b in self._per_sample:
            samples_a = np.array(self._per_sample[model_a].get(metric, []))
            samples_b = np.array(self._per_sample[model_b].get(metric, []))
            if len(samples_a) == len(samples_b) and len(samples_a) > 0:
                diffs = samples_a - samples_b
                n = len(diffs)
                bootstrap_diffs = []
                rng = np.random.default_rng(42)
                for _ in range(n_bootstrap):
                    boot_idx = rng.integers(0, n, size=n)
                    bootstrap_diffs.append(float(np.mean(diffs[boot_idx])))
                bootstrap_diffs_arr = np.array(bootstrap_diffs)
                p_value = float(np.mean(bootstrap_diffs_arr <= 0)) if difference > 0 else float(np.mean(bootstrap_diffs_arr >= 0))

        return ComparisonResult(
            model_a=model_a,
            model_b=model_b,
            metric=metric,
            score_a=score_a,
            score_b=score_b,
            difference=difference,
            p_value=p_value,
            significant=p_value < alpha,
        )

    def export_table(self) -> pd.DataFrame:
        """Export leaderboard as a pandas DataFrame."""
        if not self._results:
            return pd.DataFrame()
        df = pd.DataFrame.from_dict(self._results, orient="index")
        df.index.name = "model"
        return df.sort_values(by=df.columns[0], ascending=False)

    def to_dict(self) -> dict[str, Any]:
        """Export as dictionary."""
        return {
            "models": self._results,
            "ranking": {
                metric: self.rank_models(metric)
                for metric in (list(self._results.values())[0].keys() if self._results else [])
            },
        }
