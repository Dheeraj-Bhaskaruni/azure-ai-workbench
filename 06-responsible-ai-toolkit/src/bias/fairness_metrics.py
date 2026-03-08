"""Fairness metrics: statistical parity, equal opportunity, disparate impact, Theil index."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from src.config.logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class FairnessResult:
    """Result of a fairness metric computation."""

    metric_name: str
    value: float
    is_fair: bool
    threshold: float
    group_values: dict[str, float]
    description: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric_name": self.metric_name,
            "value": round(self.value, 4),
            "is_fair": self.is_fair,
            "threshold": self.threshold,
            "group_values": {k: round(v, 4) for k, v in self.group_values.items()},
            "description": self.description,
        }


def _group_split(
    values: np.ndarray, groups: np.ndarray
) -> dict[str, np.ndarray]:
    """Split values by group membership."""
    result: dict[str, np.ndarray] = {}
    for g in np.unique(groups):
        result[str(g)] = values[groups == g]
    return result


def statistical_parity(
    predictions: Sequence[int],
    groups: Sequence[str],
    threshold: float = 0.1,
) -> FairnessResult:
    """Compute Statistical Parity Difference.

    Measures whether different groups receive positive predictions at similar rates.
    SPD = max|P(Y=1|G=g1) - P(Y=1|G=g2)| for all group pairs.
    A value close to 0 indicates fairness.

    Args:
        predictions: Binary predicted labels.
        groups: Group membership for each sample.
        threshold: Maximum acceptable SPD.

    Returns:
        FairnessResult.
    """
    preds = np.asarray(predictions)
    grps = np.asarray(groups)
    grouped = _group_split(preds, grps)

    group_rates: dict[str, float] = {}
    for name, vals in grouped.items():
        group_rates[name] = float(vals.mean()) if len(vals) > 0 else 0.0

    rates = list(group_rates.values())
    spd = max(rates) - min(rates) if rates else 0.0

    return FairnessResult(
        metric_name="statistical_parity",
        value=spd,
        is_fair=spd <= threshold,
        threshold=threshold,
        group_values=group_rates,
        description=(
            f"Statistical Parity Difference: {spd:.4f}. "
            f"Max positive rate gap between groups. "
            f"{'Fair' if spd <= threshold else 'Unfair'} (threshold={threshold})."
        ),
    )


def equal_opportunity(
    predictions: Sequence[int],
    labels: Sequence[int],
    groups: Sequence[str],
    threshold: float = 0.1,
) -> FairnessResult:
    """Compute Equal Opportunity Difference.

    Measures whether the true positive rate (TPR) is similar across groups.
    EOD = max|TPR(g1) - TPR(g2)| for all group pairs.

    Args:
        predictions: Binary predicted labels.
        labels: Binary ground-truth labels.
        groups: Group membership.
        threshold: Maximum acceptable EOD.

    Returns:
        FairnessResult.
    """
    preds = np.asarray(predictions)
    labs = np.asarray(labels)
    grps = np.asarray(groups)

    group_tpr: dict[str, float] = {}
    for g in np.unique(grps):
        mask = grps == g
        pos_mask = labs[mask] == 1
        if pos_mask.any():
            group_tpr[str(g)] = float(preds[mask][pos_mask].mean())
        else:
            group_tpr[str(g)] = 0.0

    tprs = list(group_tpr.values())
    eod = max(tprs) - min(tprs) if tprs else 0.0

    return FairnessResult(
        metric_name="equal_opportunity",
        value=eod,
        is_fair=eod <= threshold,
        threshold=threshold,
        group_values=group_tpr,
        description=(
            f"Equal Opportunity Difference: {eod:.4f}. "
            f"Max TPR gap between groups. "
            f"{'Fair' if eod <= threshold else 'Unfair'} (threshold={threshold})."
        ),
    )


def disparate_impact(
    predictions: Sequence[int],
    groups: Sequence[str],
    threshold: float = 0.8,
) -> FairnessResult:
    """Compute Disparate Impact Ratio.

    Measures the ratio of positive prediction rates between the least and most
    favored groups. A ratio of 1.0 indicates perfect fairness.
    The four-fifths rule considers ratios below 0.8 as disparate impact.

    DI = min(P(Y=1|G=g)) / max(P(Y=1|G=g))

    Args:
        predictions: Binary predicted labels.
        groups: Group membership.
        threshold: Minimum acceptable ratio (default: 0.8 for four-fifths rule).

    Returns:
        FairnessResult.
    """
    preds = np.asarray(predictions)
    grps = np.asarray(groups)
    grouped = _group_split(preds, grps)

    group_rates: dict[str, float] = {}
    for name, vals in grouped.items():
        group_rates[name] = float(vals.mean()) if len(vals) > 0 else 0.0

    rates = [r for r in group_rates.values() if r > 0]
    if not rates or max(rates) == 0:
        di_ratio = 1.0
    else:
        di_ratio = min(rates) / max(rates)

    return FairnessResult(
        metric_name="disparate_impact",
        value=di_ratio,
        is_fair=di_ratio >= threshold,
        threshold=threshold,
        group_values=group_rates,
        description=(
            f"Disparate Impact Ratio: {di_ratio:.4f}. "
            f"Ratio of min to max positive rates. "
            f"{'Fair' if di_ratio >= threshold else 'Unfair'} (threshold={threshold})."
        ),
    )


def theil_index(
    predictions: Sequence[float] | Sequence[int],
    groups: Sequence[str],
    threshold: float = 0.1,
) -> FairnessResult:
    """Compute the Theil Index (Generalized Entropy Index with alpha=1).

    Measures inequality in prediction distribution across groups.
    T = sum_i (y_i / mu) * ln(y_i / mu) / N
    A value of 0 indicates perfect equality.

    Also decomposes into between-group and within-group components.

    Args:
        predictions: Prediction values (continuous or binary).
        groups: Group membership.
        threshold: Maximum acceptable Theil index.

    Returns:
        FairnessResult with between-group and within-group components.
    """
    preds = np.asarray(predictions, dtype=float)
    grps = np.asarray(groups)

    # Shift to positive values if needed
    if preds.min() <= 0:
        preds = preds - preds.min() + 1e-10

    mu = preds.mean()
    n = len(preds)

    # Overall Theil index
    ratios = preds / mu
    theil_total = float(np.sum(ratios * np.log(ratios)) / n)

    # Between-group component
    grouped = _group_split(preds, grps)
    group_values: dict[str, float] = {}
    between_group = 0.0

    for name, vals in grouped.items():
        g_mu = vals.mean()
        g_n = len(vals)
        group_values[name] = float(g_mu)
        if mu > 0 and g_mu > 0:
            between_group += (g_n / n) * (g_mu / mu) * np.log(g_mu / mu)

    return FairnessResult(
        metric_name="theil_index",
        value=theil_total,
        is_fair=theil_total <= threshold,
        threshold=threshold,
        group_values=group_values,
        description=(
            f"Theil Index: {theil_total:.4f} (between-group: {between_group:.4f}). "
            f"Measures inequality in predictions. "
            f"{'Fair' if theil_total <= threshold else 'Unfair'} (threshold={threshold})."
        ),
    )


def compute_all_metrics(
    predictions: Sequence[int],
    labels: Sequence[int],
    groups: Sequence[str],
    scores: Sequence[float] | None = None,
) -> dict[str, FairnessResult]:
    """Compute all fairness metrics at once.

    Args:
        predictions: Binary predicted labels.
        labels: Binary ground-truth labels.
        groups: Group membership.
        scores: Optional continuous scores.

    Returns:
        Dict mapping metric name to FairnessResult.
    """
    results: dict[str, FairnessResult] = {
        "statistical_parity": statistical_parity(predictions, groups),
        "equal_opportunity": equal_opportunity(predictions, labels, groups),
        "disparate_impact": disparate_impact(predictions, groups),
        "theil_index": theil_index(
            list(scores) if scores is not None else list(predictions),
            groups,
        ),
    }

    logger.info(
        "fairness_metrics_computed",
        metrics={k: v.value for k, v in results.items()},
        all_fair=all(v.is_fair for v in results.values()),
    )
    return results
