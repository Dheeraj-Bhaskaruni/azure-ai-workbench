"""
Side-by-side experiment and run comparison utilities.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from src.tracking.models import Experiment, Run


@dataclass
class RunComparison:
    """Side-by-side comparison of multiple runs."""
    run_ids: list[str]
    runs: list[Run]
    metric_names: list[str] = field(default_factory=list)
    param_names: list[str] = field(default_factory=list)

    @property
    def metrics_table(self) -> list[dict[str, Any]]:
        """Build a table of metric_name -> {run_id: value}."""
        rows: list[dict[str, Any]] = []
        for metric_name in self.metric_names:
            row: dict[str, Any] = {"metric": metric_name}
            for run in self.runs:
                if metric_name in run.metrics:
                    row[run.id] = run.metrics[metric_name].latest
                else:
                    row[run.id] = None
            rows.append(row)
        return rows

    @property
    def params_table(self) -> list[dict[str, Any]]:
        """Build a table of param_name -> {run_id: value}."""
        rows: list[dict[str, Any]] = []
        for param_name in self.param_names:
            row: dict[str, Any] = {"parameter": param_name}
            for run in self.runs:
                row[run.id] = run.parameters.get(param_name)
            rows.append(row)
        return rows

    @property
    def diff_params(self) -> list[dict[str, Any]]:
        """Return only parameters that differ across runs."""
        return [
            row for row in self.params_table
            if len(set(v for k, v in row.items() if k != "parameter" and v is not None)) > 1
        ]


class ExperimentComparator:
    """Compare experiments and runs side-by-side."""

    @staticmethod
    def compare_runs(runs: list[Run], metric_names: list[str] | None = None, param_names: list[str] | None = None) -> RunComparison:
        """
        Compare multiple runs.

        Args:
            runs: Runs to compare.
            metric_names: Metrics to include. None means all metrics found.
            param_names: Parameters to include. None means all parameters found.
        """
        if metric_names is None:
            all_metrics: set[str] = set()
            for run in runs:
                all_metrics.update(run.metrics.keys())
            metric_names = sorted(all_metrics)

        if param_names is None:
            all_params: set[str] = set()
            for run in runs:
                all_params.update(run.parameters.keys())
            param_names = sorted(all_params)

        return RunComparison(
            run_ids=[r.id for r in runs],
            runs=runs,
            metric_names=metric_names,
            param_names=param_names,
        )

    @staticmethod
    def rank_runs(runs: list[Run], metric_name: str, minimize: bool = True) -> list[tuple[int, Run, float | None]]:
        """
        Rank runs by a specific metric.

        Returns list of (rank, run, metric_value) tuples.
        """
        scored: list[tuple[float, Run]] = []
        unscored: list[Run] = []

        for run in runs:
            if metric_name in run.metrics and run.metrics[metric_name].latest is not None:
                scored.append((run.metrics[metric_name].latest, run))  # type: ignore
            else:
                unscored.append(run)

        scored.sort(key=lambda x: x[0], reverse=not minimize)

        results: list[tuple[int, Run, float | None]] = []
        for rank, (value, run) in enumerate(scored, start=1):
            results.append((rank, run, value))
        for run in unscored:
            results.append((len(scored) + 1, run, None))

        return results

    @staticmethod
    def compare_experiments(experiments: list[Experiment], metric_name: str, minimize: bool = True) -> list[dict[str, Any]]:
        """
        Compare experiments by their best run for a given metric.

        Returns a summary table.
        """
        rows: list[dict[str, Any]] = []
        for exp in experiments:
            best_run = exp.get_best_run(metric_name, minimize=minimize)
            rows.append({
                "experiment_id": exp.id,
                "experiment_name": exp.name,
                "num_runs": len(exp.runs),
                "num_completed": len(exp.completed_runs),
                "best_run_id": best_run.id if best_run else None,
                "best_metric_value": best_run.metrics[metric_name].latest if best_run and metric_name in best_run.metrics else None,
            })
        rows.sort(
            key=lambda r: r["best_metric_value"] if r["best_metric_value"] is not None else float("inf"),
            reverse=not minimize,
        )
        return rows

    @staticmethod
    def metric_correlation(runs: list[Run], metric_a: str, metric_b: str) -> Optional[float]:
        """Compute Pearson correlation between two metrics across runs."""
        pairs: list[tuple[float, float]] = []
        for run in runs:
            val_a = run.metrics.get(metric_a, None)
            val_b = run.metrics.get(metric_b, None)
            if val_a and val_b and val_a.latest is not None and val_b.latest is not None:
                pairs.append((val_a.latest, val_b.latest))

        if len(pairs) < 2:
            return None

        xs, ys = zip(*pairs)
        n = len(xs)
        mean_x = sum(xs) / n
        mean_y = sum(ys) / n
        cov = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys)) / n
        std_x = (sum((x - mean_x) ** 2 for x in xs) / n) ** 0.5
        std_y = (sum((y - mean_y) ** 2 for y in ys) / n) ** 0.5

        if std_x == 0 or std_y == 0:
            return None
        return cov / (std_x * std_y)
