"""
Data and model drift detection using KS test, PSI, and embedding drift.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional

import numpy as np

from src.config.logging_config import get_logger

logger = get_logger(__name__)


class DriftType(str, Enum):
    NO_DRIFT = "no_drift"
    WARNING = "warning"
    DRIFT = "drift"


@dataclass
class DriftResult:
    """Result of a drift detection test."""
    feature_name: str
    test_name: str
    statistic: float
    p_value: Optional[float] = None
    threshold: float = 0.05
    drift_type: DriftType = DriftType.NO_DRIFT
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def is_drift(self) -> bool:
        return self.drift_type == DriftType.DRIFT

    @property
    def is_warning(self) -> bool:
        return self.drift_type == DriftType.WARNING


@dataclass
class DriftReport:
    """Aggregated drift report across features."""
    results: list[DriftResult] = field(default_factory=list)
    timestamp: str = ""
    model_name: str = ""
    model_version: str = ""

    @property
    def has_drift(self) -> bool:
        return any(r.is_drift for r in self.results)

    @property
    def drifted_features(self) -> list[str]:
        return [r.feature_name for r in self.results if r.is_drift]

    @property
    def warning_features(self) -> list[str]:
        return [r.feature_name for r in self.results if r.is_warning]

    @property
    def summary(self) -> dict[str, Any]:
        return {
            "total_features": len(self.results),
            "drifted": len(self.drifted_features),
            "warnings": len(self.warning_features),
            "clean": len([r for r in self.results if r.drift_type == DriftType.NO_DRIFT]),
        }


class KSTestDetector:
    """Kolmogorov-Smirnov test for distribution drift."""

    def __init__(self, threshold: float = 0.05, warning_threshold: float = 0.1):
        self._threshold = threshold
        self._warning_threshold = warning_threshold

    def test(self, reference: np.ndarray, current: np.ndarray, feature_name: str = "") -> DriftResult:
        """Run KS test comparing reference and current distributions."""
        from scipy import stats

        stat, p_value = stats.ks_2samp(reference, current)

        if p_value < self._threshold:
            drift_type = DriftType.DRIFT
        elif p_value < self._warning_threshold:
            drift_type = DriftType.WARNING
        else:
            drift_type = DriftType.NO_DRIFT

        return DriftResult(
            feature_name=feature_name,
            test_name="ks_test",
            statistic=float(stat),
            p_value=float(p_value),
            threshold=self._threshold,
            drift_type=drift_type,
            details={
                "reference_size": len(reference),
                "current_size": len(current),
                "reference_mean": float(np.mean(reference)),
                "current_mean": float(np.mean(current)),
                "reference_std": float(np.std(reference)),
                "current_std": float(np.std(current)),
            },
        )


class PSIDetector:
    """Population Stability Index for distribution drift."""

    def __init__(self, threshold: float = 0.2, warning_threshold: float = 0.1, num_bins: int = 10):
        self._threshold = threshold
        self._warning_threshold = warning_threshold
        self._num_bins = num_bins

    def test(self, reference: np.ndarray, current: np.ndarray, feature_name: str = "") -> DriftResult:
        """Compute PSI between reference and current distributions."""
        eps = 1e-10

        # Create bins from reference distribution
        min_val = min(reference.min(), current.min())
        max_val = max(reference.max(), current.max())
        bins = np.linspace(min_val, max_val, self._num_bins + 1)

        ref_counts = np.histogram(reference, bins=bins)[0].astype(float)
        cur_counts = np.histogram(current, bins=bins)[0].astype(float)

        # Normalize to proportions
        ref_pct = ref_counts / ref_counts.sum() + eps
        cur_pct = cur_counts / cur_counts.sum() + eps

        # PSI formula
        psi = float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))

        if psi >= self._threshold:
            drift_type = DriftType.DRIFT
        elif psi >= self._warning_threshold:
            drift_type = DriftType.WARNING
        else:
            drift_type = DriftType.NO_DRIFT

        return DriftResult(
            feature_name=feature_name,
            test_name="psi",
            statistic=psi,
            threshold=self._threshold,
            drift_type=drift_type,
            details={
                "num_bins": self._num_bins,
                "bin_psi_values": [float(v) for v in (cur_pct - ref_pct) * np.log(cur_pct / ref_pct)],
            },
        )


class EmbeddingDriftDetector:
    """Detect drift in embedding space using cosine distance and MMD."""

    def __init__(self, threshold: float = 0.1, warning_threshold: float = 0.05):
        self._threshold = threshold
        self._warning_threshold = warning_threshold

    def cosine_distance_test(
        self, reference: np.ndarray, current: np.ndarray, feature_name: str = ""
    ) -> DriftResult:
        """Detect drift using mean cosine distance between embedding sets."""
        ref_centroid = np.mean(reference, axis=0)
        cur_centroid = np.mean(current, axis=0)

        # Cosine distance
        dot = np.dot(ref_centroid, cur_centroid)
        norm_ref = np.linalg.norm(ref_centroid)
        norm_cur = np.linalg.norm(cur_centroid)
        cosine_sim = dot / (norm_ref * norm_cur + 1e-10)
        distance = 1.0 - cosine_sim

        if distance >= self._threshold:
            drift_type = DriftType.DRIFT
        elif distance >= self._warning_threshold:
            drift_type = DriftType.WARNING
        else:
            drift_type = DriftType.NO_DRIFT

        return DriftResult(
            feature_name=feature_name,
            test_name="embedding_cosine_distance",
            statistic=float(distance),
            threshold=self._threshold,
            drift_type=drift_type,
            details={
                "cosine_similarity": float(cosine_sim),
                "reference_norm": float(norm_ref),
                "current_norm": float(norm_cur),
                "embedding_dim": reference.shape[1] if reference.ndim > 1 else 1,
            },
        )

    def mmd_test(
        self, reference: np.ndarray, current: np.ndarray, feature_name: str = "", kernel_bandwidth: float = 1.0
    ) -> DriftResult:
        """Maximum Mean Discrepancy test for embedding drift."""

        def rbf_kernel(x: np.ndarray, y: np.ndarray, bw: float) -> float:
            diff = x - y
            return float(np.exp(-np.sum(diff ** 2) / (2 * bw ** 2)))

        n = min(len(reference), 500)
        m = min(len(current), 500)
        ref_sample = reference[np.random.choice(len(reference), n, replace=False)]
        cur_sample = current[np.random.choice(len(current), m, replace=False)]

        # Compute MMD^2
        xx = sum(rbf_kernel(ref_sample[i], ref_sample[j], kernel_bandwidth) for i in range(n) for j in range(i + 1, n))
        yy = sum(rbf_kernel(cur_sample[i], cur_sample[j], kernel_bandwidth) for i in range(m) for j in range(i + 1, m))
        xy = sum(rbf_kernel(ref_sample[i], cur_sample[j], kernel_bandwidth) for i in range(n) for j in range(m))

        mmd2 = 2 * xx / (n * (n - 1) + 1e-10) + 2 * yy / (m * (m - 1) + 1e-10) - 2 * xy / (n * m + 1e-10)
        mmd = float(math.sqrt(max(mmd2, 0)))

        if mmd >= self._threshold:
            drift_type = DriftType.DRIFT
        elif mmd >= self._warning_threshold:
            drift_type = DriftType.WARNING
        else:
            drift_type = DriftType.NO_DRIFT

        return DriftResult(
            feature_name=feature_name,
            test_name="mmd",
            statistic=mmd,
            threshold=self._threshold,
            drift_type=drift_type,
            details={"mmd_squared": mmd2, "sample_size_ref": n, "sample_size_cur": m},
        )


class DriftDetector:
    """Unified drift detection across multiple features and methods."""

    def __init__(
        self,
        ks_threshold: float = 0.05,
        psi_threshold: float = 0.2,
        embedding_threshold: float = 0.1,
    ):
        self._ks = KSTestDetector(threshold=ks_threshold)
        self._psi = PSIDetector(threshold=psi_threshold)
        self._embedding = EmbeddingDriftDetector(threshold=embedding_threshold)

    def detect_feature_drift(
        self,
        reference_data: dict[str, np.ndarray],
        current_data: dict[str, np.ndarray],
        model_name: str = "",
        model_version: str = "",
    ) -> DriftReport:
        """
        Run drift detection on tabular features using KS test and PSI.

        Args:
            reference_data: Feature name -> reference distribution array.
            current_data: Feature name -> current distribution array.
        """
        results: list[DriftResult] = []
        common_features = set(reference_data.keys()) & set(current_data.keys())

        for feature in sorted(common_features):
            ref = reference_data[feature]
            cur = current_data[feature]

            ks_result = self._ks.test(ref, cur, feature_name=feature)
            psi_result = self._psi.test(ref, cur, feature_name=feature)

            # Use the more severe result
            if ks_result.drift_type.value > psi_result.drift_type.value:
                results.append(ks_result)
            else:
                results.append(psi_result)

        report = DriftReport(
            results=results,
            timestamp=datetime.utcnow().isoformat() if True else "",
            model_name=model_name,
            model_version=model_version,
        )

        if report.has_drift:
            logger.warning("Drift detected", model=model_name, drifted_features=report.drifted_features)

        return report

    def detect_embedding_drift(
        self,
        reference_embeddings: np.ndarray,
        current_embeddings: np.ndarray,
        feature_name: str = "embeddings",
        model_name: str = "",
    ) -> DriftResult:
        """Run embedding drift detection using cosine distance."""
        return self._embedding.cosine_distance_test(reference_embeddings, current_embeddings, feature_name)


# Import datetime at module level for DriftReport timestamp
from datetime import datetime
