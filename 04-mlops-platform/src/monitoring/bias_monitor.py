"""
Bias monitoring using fairness metrics inspired by AI Fairness 360.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional

import numpy as np

from src.config.logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class FairnessMetric:
    """A single fairness metric result."""
    name: str
    value: float
    threshold: float
    passed: bool
    group_values: dict[str, float] = field(default_factory=dict)
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class BiasReport:
    """Complete bias assessment report."""
    model_name: str
    model_version: str
    protected_attribute: str
    metrics: list[FairnessMetric] = field(default_factory=list)
    timestamp: str = ""
    overall_fair: bool = True
    recommendations: list[str] = field(default_factory=list)

    @property
    def failed_metrics(self) -> list[FairnessMetric]:
        return [m for m in self.metrics if not m.passed]


class BiasMonitor:
    """
    Monitors model predictions for bias across protected groups.
    Implements fairness metrics: demographic parity, equalized odds,
    equal opportunity, predictive parity, and disparate impact.
    """

    def __init__(
        self,
        demographic_parity_threshold: float = 0.1,
        equalized_odds_threshold: float = 0.1,
        disparate_impact_threshold: float = 0.8,
    ):
        self._dp_threshold = demographic_parity_threshold
        self._eo_threshold = equalized_odds_threshold
        self._di_threshold = disparate_impact_threshold
        self._reports: list[BiasReport] = []

    def compute_demographic_parity(
        self,
        predictions: np.ndarray,
        protected: np.ndarray,
    ) -> FairnessMetric:
        """
        Demographic Parity: P(Y_hat=1|A=a) should be same for all groups a.
        Measures the max difference in positive prediction rates.
        """
        groups = np.unique(protected)
        group_rates: dict[str, float] = {}

        for g in groups:
            mask = protected == g
            rate = float(np.mean(predictions[mask] > 0.5))
            group_rates[str(g)] = rate

        rates = list(group_rates.values())
        disparity = max(rates) - min(rates) if len(rates) >= 2 else 0.0

        return FairnessMetric(
            name="demographic_parity",
            value=disparity,
            threshold=self._dp_threshold,
            passed=disparity <= self._dp_threshold,
            group_values=group_rates,
            details={"max_rate": max(rates, default=0), "min_rate": min(rates, default=0)},
        )

    def compute_equalized_odds(
        self,
        predictions: np.ndarray,
        labels: np.ndarray,
        protected: np.ndarray,
    ) -> FairnessMetric:
        """
        Equalized Odds: TPR and FPR should be same across groups.
        Returns the maximum of TPR difference and FPR difference.
        """
        groups = np.unique(protected)
        group_tpr: dict[str, float] = {}
        group_fpr: dict[str, float] = {}

        pred_binary = predictions > 0.5

        for g in groups:
            mask = protected == g
            g_pred = pred_binary[mask]
            g_label = labels[mask]

            tp = np.sum(g_pred & (g_label == 1))
            fn = np.sum(~g_pred & (g_label == 1))
            fp = np.sum(g_pred & (g_label == 0))
            tn = np.sum(~g_pred & (g_label == 0))

            tpr = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
            fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0

            group_tpr[str(g)] = tpr
            group_fpr[str(g)] = fpr

        tpr_vals = list(group_tpr.values())
        fpr_vals = list(group_fpr.values())
        tpr_diff = max(tpr_vals) - min(tpr_vals) if len(tpr_vals) >= 2 else 0.0
        fpr_diff = max(fpr_vals) - min(fpr_vals) if len(fpr_vals) >= 2 else 0.0
        max_diff = max(tpr_diff, fpr_diff)

        return FairnessMetric(
            name="equalized_odds",
            value=max_diff,
            threshold=self._eo_threshold,
            passed=max_diff <= self._eo_threshold,
            group_values={f"{g}_tpr": v for g, v in group_tpr.items()} | {f"{g}_fpr": v for g, v in group_fpr.items()},
            details={"tpr_difference": tpr_diff, "fpr_difference": fpr_diff},
        )

    def compute_equal_opportunity(
        self,
        predictions: np.ndarray,
        labels: np.ndarray,
        protected: np.ndarray,
    ) -> FairnessMetric:
        """
        Equal Opportunity: TPR should be same across groups.
        A relaxation of equalized odds focusing only on positive class.
        """
        groups = np.unique(protected)
        group_tpr: dict[str, float] = {}
        pred_binary = predictions > 0.5

        for g in groups:
            mask = protected == g
            g_pred = pred_binary[mask]
            g_label = labels[mask]
            tp = np.sum(g_pred & (g_label == 1))
            fn = np.sum(~g_pred & (g_label == 1))
            tpr = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
            group_tpr[str(g)] = tpr

        vals = list(group_tpr.values())
        diff = max(vals) - min(vals) if len(vals) >= 2 else 0.0

        return FairnessMetric(
            name="equal_opportunity",
            value=diff,
            threshold=self._eo_threshold,
            passed=diff <= self._eo_threshold,
            group_values=group_tpr,
        )

    def compute_disparate_impact(
        self,
        predictions: np.ndarray,
        protected: np.ndarray,
        privileged_group: Any = None,
    ) -> FairnessMetric:
        """
        Disparate Impact: ratio of positive rates between unprivileged and privileged groups.
        Should be >= threshold (e.g., 0.8 for the 80% rule).
        """
        groups = np.unique(protected)
        group_rates: dict[str, float] = {}

        for g in groups:
            mask = protected == g
            rate = float(np.mean(predictions[mask] > 0.5))
            group_rates[str(g)] = rate

        if privileged_group is not None:
            priv_rate = group_rates.get(str(privileged_group), 0.0)
        else:
            priv_rate = max(group_rates.values()) if group_rates else 0.0

        if priv_rate == 0:
            di_ratio = 1.0
        else:
            unpriv_rate = min(group_rates.values()) if group_rates else 0.0
            di_ratio = unpriv_rate / priv_rate

        return FairnessMetric(
            name="disparate_impact",
            value=di_ratio,
            threshold=self._di_threshold,
            passed=di_ratio >= self._di_threshold,
            group_values=group_rates,
            details={"privileged_rate": priv_rate, "disparate_impact_ratio": di_ratio},
        )

    def compute_predictive_parity(
        self,
        predictions: np.ndarray,
        labels: np.ndarray,
        protected: np.ndarray,
    ) -> FairnessMetric:
        """Predictive Parity: PPV (precision) should be same across groups."""
        groups = np.unique(protected)
        group_ppv: dict[str, float] = {}
        pred_binary = predictions > 0.5

        for g in groups:
            mask = protected == g
            g_pred = pred_binary[mask]
            g_label = labels[mask]
            tp = np.sum(g_pred & (g_label == 1))
            fp = np.sum(g_pred & (g_label == 0))
            ppv = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
            group_ppv[str(g)] = ppv

        vals = list(group_ppv.values())
        diff = max(vals) - min(vals) if len(vals) >= 2 else 0.0

        return FairnessMetric(
            name="predictive_parity",
            value=diff,
            threshold=self._dp_threshold,
            passed=diff <= self._dp_threshold,
            group_values=group_ppv,
        )

    def full_audit(
        self,
        model_name: str,
        model_version: str,
        predictions: np.ndarray,
        labels: np.ndarray,
        protected: np.ndarray,
        protected_attribute_name: str = "protected",
        privileged_group: Any = None,
    ) -> BiasReport:
        """Run a complete fairness audit and generate a report."""
        metrics: list[FairnessMetric] = [
            self.compute_demographic_parity(predictions, protected),
            self.compute_equalized_odds(predictions, labels, protected),
            self.compute_equal_opportunity(predictions, labels, protected),
            self.compute_disparate_impact(predictions, protected, privileged_group),
            self.compute_predictive_parity(predictions, labels, protected),
        ]

        overall_fair = all(m.passed for m in metrics)
        recommendations: list[str] = []
        for m in metrics:
            if not m.passed:
                recommendations.append(f"Investigate {m.name}: value={m.value:.4f}, threshold={m.threshold:.4f}")

        report = BiasReport(
            model_name=model_name,
            model_version=model_version,
            protected_attribute=protected_attribute_name,
            metrics=metrics,
            timestamp=datetime.utcnow().isoformat(),
            overall_fair=overall_fair,
            recommendations=recommendations,
        )

        self._reports.append(report)
        logger.info("Bias audit complete", model=model_name, fair=overall_fair, num_failed=len(report.failed_metrics))
        return report

    def get_reports(self, model_name: str | None = None) -> list[BiasReport]:
        if model_name:
            return [r for r in self._reports if r.model_name == model_name]
        return list(self._reports)
