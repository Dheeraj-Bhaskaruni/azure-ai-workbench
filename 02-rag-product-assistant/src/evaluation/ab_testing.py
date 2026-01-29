"""A/B comparison of RAG configurations with statistical significance testing."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from src.config.logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class ABSample:
    """Paired metric observations from two RAG variants."""

    query: str
    metric_a: float
    metric_b: float
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ABTestResult:
    """Result of an A/B statistical comparison."""

    metric_name: str
    mean_a: float
    mean_b: float
    std_a: float
    std_b: float
    difference: float
    relative_improvement: float
    t_statistic: float
    p_value: float
    is_significant: bool
    confidence_level: float
    num_samples: int
    winner: str  # "A", "B", or "inconclusive"


class ABTestRunner:
    """Runs A/B comparison tests between two RAG configurations."""

    def __init__(self, confidence_level: float = 0.95) -> None:
        """Initialize the A/B test runner.

        Args:
            confidence_level: Confidence level for significance testing (e.g. 0.95).
        """
        self.confidence_level = confidence_level
        # Critical t-values for common confidence levels (two-tailed, large df approximation)
        self._critical_values = {
            0.90: 1.645,
            0.95: 1.960,
            0.99: 2.576,
        }

    def compare(self, samples: list[ABSample], metric_name: str = "metric") -> ABTestResult:
        """Perform a paired t-test comparing variant A vs variant B.

        Args:
            samples: List of paired observations.
            metric_name: Name of the metric being compared.

        Returns:
            ABTestResult with statistical analysis.
        """
        if len(samples) < 2:
            return ABTestResult(
                metric_name=metric_name,
                mean_a=0.0,
                mean_b=0.0,
                std_a=0.0,
                std_b=0.0,
                difference=0.0,
                relative_improvement=0.0,
                t_statistic=0.0,
                p_value=1.0,
                is_significant=False,
                confidence_level=self.confidence_level,
                num_samples=len(samples),
                winner="inconclusive",
            )

        values_a = [s.metric_a for s in samples]
        values_b = [s.metric_b for s in samples]

        mean_a = sum(values_a) / len(values_a)
        mean_b = sum(values_b) / len(values_b)

        std_a = self._std(values_a, mean_a)
        std_b = self._std(values_b, mean_b)

        # Paired differences
        differences = [a - b for a, b in zip(values_a, values_b)]
        mean_diff = sum(differences) / len(differences)
        std_diff = self._std(differences, mean_diff)

        n = len(samples)
        se = std_diff / math.sqrt(n) if n > 0 else 0.0

        t_stat = mean_diff / se if se > 0 else 0.0
        p_value = self._approximate_p_value(t_stat, n - 1)

        alpha = 1 - self.confidence_level
        is_significant = p_value < alpha

        relative_improvement = (mean_a - mean_b) / abs(mean_b) if mean_b != 0 else 0.0

        if is_significant:
            winner = "A" if mean_a > mean_b else "B"
        else:
            winner = "inconclusive"

        result = ABTestResult(
            metric_name=metric_name,
            mean_a=mean_a,
            mean_b=mean_b,
            std_a=std_a,
            std_b=std_b,
            difference=mean_diff,
            relative_improvement=relative_improvement,
            t_statistic=t_stat,
            p_value=p_value,
            is_significant=is_significant,
            confidence_level=self.confidence_level,
            num_samples=n,
            winner=winner,
        )

        logger.info(
            "ab_test_complete",
            metric=metric_name,
            mean_a=mean_a,
            mean_b=mean_b,
            p_value=p_value,
            significant=is_significant,
            winner=winner,
        )

        return result

    def compare_multiple_metrics(
        self,
        samples_by_metric: dict[str, list[ABSample]],
    ) -> dict[str, ABTestResult]:
        """Compare multiple metrics at once.

        Args:
            samples_by_metric: Dict mapping metric name -> list of ABSample.

        Returns:
            Dict mapping metric name -> ABTestResult.
        """
        results: dict[str, ABTestResult] = {}
        for metric_name, samples in samples_by_metric.items():
            results[metric_name] = self.compare(samples, metric_name)
        return results

    @staticmethod
    def _std(values: list[float], mean: float) -> float:
        """Compute sample standard deviation."""
        n = len(values)
        if n < 2:
            return 0.0
        variance = sum((x - mean) ** 2 for x in values) / (n - 1)
        return math.sqrt(variance)

    @staticmethod
    def _approximate_p_value(t_stat: float, df: int) -> float:
        """Approximate two-tailed p-value for a t-statistic using normal approximation.

        For large df this is a reasonable approximation.

        Args:
            t_stat: The t-statistic.
            df: Degrees of freedom.

        Returns:
            Approximate two-tailed p-value.
        """
        # Use the normal CDF approximation for the t-distribution
        # This is acceptable for df > 30; for smaller df it's a rough estimate
        abs_t = abs(t_stat)

        # Abramowitz and Stegun approximation for normal CDF
        p = 0.3275911
        a1 = 0.254829592
        a2 = -0.284496736
        a3 = 1.421413741
        a4 = -1.453152027
        a5 = 1.061405429

        x = abs_t / math.sqrt(2)
        t_val = 1.0 / (1.0 + p * x)
        poly = t_val * (a1 + t_val * (a2 + t_val * (a3 + t_val * (a4 + t_val * a5))))
        erf_approx = 1.0 - poly * math.exp(-x * x)
        normal_cdf = 0.5 * (1.0 + erf_approx)

        # Two-tailed p-value
        p_value = 2.0 * (1.0 - normal_cdf)
        return max(0.0, min(1.0, p_value))
