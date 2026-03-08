"""Analyze model predictions across protected demographic groups."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as np

from src.config.logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class GroupMetrics:
    """Metrics computed for a single demographic group."""

    group_name: str
    count: int
    positive_rate: float
    true_positive_rate: float
    false_positive_rate: float
    accuracy: float
    average_score: float
    score_std: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "group_name": self.group_name,
            "count": self.count,
            "positive_rate": round(self.positive_rate, 4),
            "true_positive_rate": round(self.true_positive_rate, 4),
            "false_positive_rate": round(self.false_positive_rate, 4),
            "accuracy": round(self.accuracy, 4),
            "average_score": round(self.average_score, 4),
            "score_std": round(self.score_std, 4),
        }


@dataclass
class DemographicReport:
    """Full demographic analysis report."""

    attribute: str
    group_metrics: dict[str, GroupMetrics] = field(default_factory=dict)
    parity_gaps: dict[str, float] = field(default_factory=dict)
    max_disparity: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "attribute": self.attribute,
            "group_metrics": {k: v.to_dict() for k, v in self.group_metrics.items()},
            "parity_gaps": {k: round(v, 4) for k, v in self.parity_gaps.items()},
            "max_disparity": round(self.max_disparity, 4),
        }


class DemographicAnalyzer:
    """Analyze how model predictions vary across protected demographic groups.

    Computes per-group accuracy, positive rates, and identifies disparities.
    """

    def __init__(self, protected_attributes: list[str] | None = None) -> None:
        from src.config.settings import get_settings

        settings = get_settings().bias
        self.protected_attributes = protected_attributes or settings.protected_attributes

    def analyze(
        self,
        predictions: Sequence[int] | np.ndarray,
        labels: Sequence[int] | np.ndarray,
        groups: Sequence[str] | np.ndarray,
        scores: Sequence[float] | np.ndarray | None = None,
        attribute_name: str = "group",
    ) -> DemographicReport:
        """Analyze predictions broken down by demographic group.

        Args:
            predictions: Binary predicted labels (0 or 1).
            labels: Binary ground-truth labels (0 or 1).
            groups: Group membership for each sample.
            scores: Optional continuous prediction scores.
            attribute_name: Name of the protected attribute.

        Returns:
            DemographicReport with per-group metrics and disparity analysis.
        """
        preds = np.asarray(predictions)
        labs = np.asarray(labels)
        grps = np.asarray(groups)
        scrs = np.asarray(scores) if scores is not None else preds.astype(float)

        unique_groups = np.unique(grps)
        report = DemographicReport(attribute=attribute_name)

        for group in unique_groups:
            mask = grps == group
            g_preds = preds[mask]
            g_labs = labs[mask]
            g_scores = scrs[mask]
            count = int(mask.sum())

            if count == 0:
                continue

            positive_rate = float(g_preds.mean())
            accuracy = float((g_preds == g_labs).mean())
            avg_score = float(g_scores.mean())
            std_score = float(g_scores.std())

            # True positive rate (recall)
            pos_mask = g_labs == 1
            tpr = float(g_preds[pos_mask].mean()) if pos_mask.any() else 0.0

            # False positive rate
            neg_mask = g_labs == 0
            fpr = float(g_preds[neg_mask].mean()) if neg_mask.any() else 0.0

            gm = GroupMetrics(
                group_name=str(group),
                count=count,
                positive_rate=positive_rate,
                true_positive_rate=tpr,
                false_positive_rate=fpr,
                accuracy=accuracy,
                average_score=avg_score,
                score_std=std_score,
            )
            report.group_metrics[str(group)] = gm

        # Compute parity gaps between all pairs
        group_names = list(report.group_metrics.keys())
        max_disparity = 0.0
        for i, g1 in enumerate(group_names):
            for g2 in group_names[i + 1 :]:
                gap = abs(
                    report.group_metrics[g1].positive_rate
                    - report.group_metrics[g2].positive_rate
                )
                key = f"{g1}_vs_{g2}"
                report.parity_gaps[key] = gap
                max_disparity = max(max_disparity, gap)

        report.max_disparity = max_disparity

        logger.info(
            "demographic_analysis_complete",
            attribute=attribute_name,
            num_groups=len(group_names),
            max_disparity=max_disparity,
        )
        return report

    def compare_models(
        self,
        model_predictions: dict[str, Sequence[int]],
        labels: Sequence[int],
        groups: Sequence[str],
        attribute_name: str = "group",
    ) -> dict[str, DemographicReport]:
        """Compare demographic fairness across multiple models.

        Args:
            model_predictions: Mapping of model name to predictions.
            labels: Ground-truth labels.
            groups: Group memberships.
            attribute_name: Name of the protected attribute.

        Returns:
            Dict mapping model name to its DemographicReport.
        """
        reports: dict[str, DemographicReport] = {}
        for model_name, preds in model_predictions.items():
            reports[model_name] = self.analyze(
                preds, labels, groups, attribute_name=attribute_name
            )
        return reports

    def intersectional_analysis(
        self,
        predictions: Sequence[int],
        labels: Sequence[int],
        group_attributes: dict[str, Sequence[str]],
    ) -> dict[str, DemographicReport]:
        """Analyze fairness across intersectional group identities.

        Args:
            predictions: Binary predicted labels.
            labels: Ground-truth labels.
            group_attributes: Dict mapping attribute name to group memberships.

        Returns:
            Dict of reports, including one for each attribute and one intersectional.
        """
        reports: dict[str, DemographicReport] = {}

        # Individual attributes
        for attr_name, groups in group_attributes.items():
            reports[attr_name] = self.analyze(
                predictions, labels, groups, attribute_name=attr_name
            )

        # Intersectional
        if len(group_attributes) >= 2:
            attr_names = list(group_attributes.keys())
            attr_values = [np.asarray(group_attributes[a]) for a in attr_names]
            intersectional_groups = np.array(
                ["_".join(str(v[i]) for v in attr_values) for i in range(len(predictions))]
            )
            reports["intersectional"] = self.analyze(
                predictions,
                labels,
                intersectional_groups,
                attribute_name="intersectional",
            )

        return reports
