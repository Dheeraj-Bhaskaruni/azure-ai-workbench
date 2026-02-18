"""
Automated model evaluation with regression detection.
"""
from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Optional

from pydantic import BaseModel, Field

from src.config.logging_config import get_logger

logger = get_logger(__name__)


class EvaluationMetric(BaseModel):
    """A single evaluation metric with comparison."""
    name: str
    value: float
    baseline_value: Optional[float] = None
    threshold: Optional[float] = None
    higher_is_better: bool = True
    passed: bool = True
    regression_detected: bool = False
    change_pct: Optional[float] = None


class EvaluationReport(BaseModel):
    """Complete evaluation report for a model version."""
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    model_name: str
    model_version: str
    baseline_version: Optional[str] = None
    metrics: list[EvaluationMetric] = Field(default_factory=list)
    overall_passed: bool = True
    regression_detected: bool = False
    dataset_info: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=datetime.utcnow)
    duration_seconds: float = 0.0
    notes: str = ""

    @property
    def failed_metrics(self) -> list[EvaluationMetric]:
        return [m for m in self.metrics if not m.passed]

    @property
    def regressed_metrics(self) -> list[EvaluationMetric]:
        return [m for m in self.metrics if m.regression_detected]


# Standard metric definitions: name -> higher_is_better
STANDARD_METRICS: dict[str, bool] = {
    "accuracy": True,
    "precision": True,
    "recall": True,
    "f1": True,
    "f1_macro": True,
    "f1_weighted": True,
    "auc": True,
    "auc_roc": True,
    "r2": True,
    "mse": False,
    "rmse": False,
    "mae": False,
    "log_loss": False,
    "latency_p50_ms": False,
    "latency_p99_ms": False,
}


class ModelEvaluator:
    """
    Evaluates models automatically and detects regressions.
    Compares candidate model against baseline using configurable thresholds.
    """

    def __init__(
        self,
        regression_tolerance: float = 0.05,
        default_thresholds: dict[str, float] | None = None,
    ):
        self._regression_tolerance = regression_tolerance
        self._default_thresholds = default_thresholds or {}
        self._reports: dict[str, EvaluationReport] = {}

    def evaluate(
        self,
        model_name: str,
        model_version: str,
        metrics: dict[str, float],
        baseline_metrics: dict[str, float] | None = None,
        baseline_version: str | None = None,
        thresholds: dict[str, float] | None = None,
        dataset_info: dict[str, Any] | None = None,
    ) -> EvaluationReport:
        """
        Evaluate model metrics against thresholds and baseline.

        Args:
            model_name: Name of the model.
            model_version: Version being evaluated.
            metrics: Current model metrics.
            baseline_metrics: Metrics from the baseline/production model.
            baseline_version: Version of the baseline model.
            thresholds: Minimum acceptable values (for higher-is-better) or max (for lower-is-better).
            dataset_info: Information about evaluation dataset.
        """
        start = datetime.utcnow()
        thresholds = {**self._default_thresholds, **(thresholds or {})}
        baseline_metrics = baseline_metrics or {}

        eval_metrics: list[EvaluationMetric] = []
        overall_passed = True
        any_regression = False

        for metric_name, value in metrics.items():
            higher_is_better = STANDARD_METRICS.get(metric_name, True)
            baseline_value = baseline_metrics.get(metric_name)
            threshold = thresholds.get(metric_name)

            passed = True
            regression = False
            change_pct = None

            # Check threshold
            if threshold is not None:
                if higher_is_better and value < threshold:
                    passed = False
                elif not higher_is_better and value > threshold:
                    passed = False

            # Check regression
            if baseline_value is not None and baseline_value != 0:
                if higher_is_better:
                    change_pct = ((value - baseline_value) / abs(baseline_value)) * 100
                    if (baseline_value - value) > self._regression_tolerance * abs(baseline_value):
                        regression = True
                else:
                    change_pct = ((baseline_value - value) / abs(baseline_value)) * 100
                    if (value - baseline_value) > self._regression_tolerance * abs(baseline_value):
                        regression = True

            if not passed:
                overall_passed = False
            if regression:
                any_regression = True

            eval_metrics.append(EvaluationMetric(
                name=metric_name,
                value=value,
                baseline_value=baseline_value,
                threshold=threshold,
                higher_is_better=higher_is_better,
                passed=passed,
                regression_detected=regression,
                change_pct=change_pct,
            ))

        duration = (datetime.utcnow() - start).total_seconds()
        report = EvaluationReport(
            model_name=model_name,
            model_version=model_version,
            baseline_version=baseline_version,
            metrics=eval_metrics,
            overall_passed=overall_passed and not any_regression,
            regression_detected=any_regression,
            dataset_info=dataset_info or {},
            duration_seconds=duration,
        )

        self._reports[report.id] = report
        logger.info(
            "Evaluation complete",
            model=model_name,
            version=model_version,
            passed=report.overall_passed,
            regression=report.regression_detected,
            num_metrics=len(eval_metrics),
        )
        return report

    def get_report(self, report_id: str) -> Optional[EvaluationReport]:
        return self._reports.get(report_id)

    def list_reports(self, model_name: str | None = None) -> list[EvaluationReport]:
        reports = list(self._reports.values())
        if model_name:
            reports = [r for r in reports if r.model_name == model_name]
        return sorted(reports, key=lambda r: r.created_at, reverse=True)

    def compare_versions(
        self,
        model_name: str,
        version_a: str,
        version_b: str,
    ) -> dict[str, Any]:
        """Compare evaluation reports of two versions."""
        reports_a = [r for r in self._reports.values() if r.model_name == model_name and r.model_version == version_a]
        reports_b = [r for r in self._reports.values() if r.model_name == model_name and r.model_version == version_b]

        if not reports_a or not reports_b:
            return {"error": "Reports not found for one or both versions"}

        report_a = reports_a[0]
        report_b = reports_b[0]

        comparison: dict[str, Any] = {
            "version_a": version_a,
            "version_b": version_b,
            "metrics": {},
        }

        metrics_a = {m.name: m.value for m in report_a.metrics}
        metrics_b = {m.name: m.value for m in report_b.metrics}

        all_names = set(metrics_a.keys()) | set(metrics_b.keys())
        for name in sorted(all_names):
            val_a = metrics_a.get(name)
            val_b = metrics_b.get(name)
            comparison["metrics"][name] = {
                "version_a": val_a,
                "version_b": val_b,
                "diff": (val_b - val_a) if val_a is not None and val_b is not None else None,
            }

        return comparison
