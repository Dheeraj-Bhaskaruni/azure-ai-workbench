"""
Output quality monitoring with sampling and scoring.
"""
from __future__ import annotations

import random
import uuid
from collections import defaultdict
from datetime import datetime, timedelta
from typing import Any, Callable, Optional

from pydantic import BaseModel, Field

from src.config.logging_config import get_logger

logger = get_logger(__name__)


class QualitySample(BaseModel):
    """A sampled prediction for quality review."""
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    model_name: str
    model_version: str
    input_data: dict[str, Any] = Field(default_factory=dict)
    output: Any = None
    ground_truth: Optional[Any] = None
    quality_score: Optional[float] = None
    reviewed: bool = False
    reviewer: Optional[str] = None
    review_notes: str = ""
    flagged: bool = False
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class QualityReport(BaseModel):
    """Aggregated quality report."""
    model_name: str
    model_version: str
    total_samples: int = 0
    reviewed_samples: int = 0
    flagged_samples: int = 0
    average_score: Optional[float] = None
    score_distribution: dict[str, int] = Field(default_factory=dict)
    period_start: datetime = Field(default_factory=datetime.utcnow)
    period_end: datetime = Field(default_factory=datetime.utcnow)
    issues: list[str] = Field(default_factory=list)


class QualityMonitor:
    """
    Monitors model output quality by sampling predictions,
    computing quality scores, and flagging problematic outputs.
    """

    def __init__(
        self,
        sample_rate: float = 0.01,
        max_samples: int = 10_000,
        quality_threshold: float = 0.7,
    ):
        self._sample_rate = sample_rate
        self._max_samples = max_samples
        self._quality_threshold = quality_threshold
        self._samples: list[QualitySample] = []
        self._scorers: dict[str, Callable[[Any, Any], float]] = {}
        self._rules: list[Callable[[Any, Any], bool]] = []  # Returns True if flagged

    def register_scorer(self, name: str, scorer: Callable[[Any, Any], float]) -> None:
        """Register a quality scoring function. Scorer(output, input) -> score [0,1]."""
        self._scorers[name] = scorer

    def register_flag_rule(self, rule: Callable[[Any, Any], bool]) -> None:
        """Register a rule that flags outputs. Rule(output, input) -> True if flagged."""
        self._rules.append(rule)

    def should_sample(self) -> bool:
        """Determine if this prediction should be sampled."""
        return random.random() < self._sample_rate

    def record_prediction(
        self,
        model_name: str,
        model_version: str,
        input_data: dict[str, Any],
        output: Any,
        ground_truth: Any = None,
        force_sample: bool = False,
    ) -> Optional[QualitySample]:
        """Record a prediction, sampling based on configured rate."""
        if not force_sample and not self.should_sample():
            return None

        # Compute quality score
        scores: list[float] = []
        for name, scorer in self._scorers.items():
            try:
                score = scorer(output, input_data)
                scores.append(score)
            except Exception as e:
                logger.warning("Quality scorer failed", scorer=name, error=str(e))

        avg_score = sum(scores) / len(scores) if scores else None

        # Check flag rules
        flagged = False
        for rule in self._rules:
            try:
                if rule(output, input_data):
                    flagged = True
                    break
            except Exception:
                pass

        # Also flag if below quality threshold
        if avg_score is not None and avg_score < self._quality_threshold:
            flagged = True

        sample = QualitySample(
            model_name=model_name,
            model_version=model_version,
            input_data=input_data,
            output=output,
            ground_truth=ground_truth,
            quality_score=avg_score,
            flagged=flagged,
        )

        self._samples.append(sample)
        if len(self._samples) > self._max_samples:
            self._samples = self._samples[-self._max_samples:]

        if flagged:
            logger.warning("Quality flag", model=model_name, score=avg_score, sample_id=sample.id)

        return sample

    def review_sample(self, sample_id: str, reviewer: str, quality_score: float, notes: str = "") -> Optional[QualitySample]:
        """Submit a human review for a sampled prediction."""
        for sample in self._samples:
            if sample.id == sample_id:
                sample.reviewed = True
                sample.reviewer = reviewer
                sample.quality_score = quality_score
                sample.review_notes = notes
                if quality_score < self._quality_threshold:
                    sample.flagged = True
                return sample
        return None

    def get_samples(
        self,
        model_name: str,
        flagged_only: bool = False,
        unreviewed_only: bool = False,
        limit: int = 100,
    ) -> list[QualitySample]:
        """Retrieve quality samples with filtering."""
        results = [s for s in self._samples if s.model_name == model_name]
        if flagged_only:
            results = [s for s in results if s.flagged]
        if unreviewed_only:
            results = [s for s in results if not s.reviewed]
        return results[-limit:]

    def generate_report(
        self,
        model_name: str,
        model_version: str | None = None,
        window_hours: int = 24,
    ) -> QualityReport:
        """Generate a quality report for a model."""
        since = datetime.utcnow() - timedelta(hours=window_hours)
        samples = [
            s for s in self._samples
            if s.model_name == model_name
            and s.timestamp >= since
            and (model_version is None or s.model_version == model_version)
        ]

        version = model_version or (samples[0].model_version if samples else "unknown")
        reviewed = [s for s in samples if s.reviewed]
        flagged = [s for s in samples if s.flagged]
        scored = [s for s in samples if s.quality_score is not None]

        avg_score = sum(s.quality_score for s in scored) / len(scored) if scored else None

        # Score distribution buckets
        distribution: dict[str, int] = {"excellent": 0, "good": 0, "fair": 0, "poor": 0}
        for s in scored:
            if s.quality_score >= 0.9:  # type: ignore
                distribution["excellent"] += 1
            elif s.quality_score >= 0.7:  # type: ignore
                distribution["good"] += 1
            elif s.quality_score >= 0.5:  # type: ignore
                distribution["fair"] += 1
            else:
                distribution["poor"] += 1

        issues: list[str] = []
        if flagged:
            issues.append(f"{len(flagged)} flagged samples out of {len(samples)}")
        if avg_score is not None and avg_score < self._quality_threshold:
            issues.append(f"Average quality score {avg_score:.3f} below threshold {self._quality_threshold}")

        return QualityReport(
            model_name=model_name,
            model_version=version,
            total_samples=len(samples),
            reviewed_samples=len(reviewed),
            flagged_samples=len(flagged),
            average_score=avg_score,
            score_distribution=distribution,
            period_start=since,
            period_end=datetime.utcnow(),
            issues=issues,
        )
