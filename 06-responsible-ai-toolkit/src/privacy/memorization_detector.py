"""Detect memorization in language models: exact match and membership inference."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as np

from src.config.logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class MemorizationResult:
    """Result of a memorization test for a single example."""

    text: str
    is_memorized: bool
    confidence: float
    method: str
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text[:200],
            "is_memorized": self.is_memorized,
            "confidence": round(self.confidence, 4),
            "method": self.method,
            "details": self.details,
        }


@dataclass
class MemorizationReport:
    """Aggregated memorization detection report."""

    total_tested: int = 0
    memorized_count: int = 0
    memorization_rate: float = 0.0
    results: list[MemorizationResult] = field(default_factory=list)
    method: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_tested": self.total_tested,
            "memorized_count": self.memorized_count,
            "memorization_rate": round(self.memorization_rate, 4),
            "method": self.method,
            "top_memorized": [
                r.to_dict()
                for r in sorted(self.results, key=lambda r: r.confidence, reverse=True)[:10]
                if r.is_memorized
            ],
        }


class ExactMatchDetector:
    """Detect memorization via exact string matching between model output and training data.

    Prompts the model with prefixes from the training data and checks if it
    can reproduce the continuation exactly.
    """

    def __init__(
        self,
        generate_fn: Callable[[str], str],
        min_match_length: int = 50,
        prefix_length: int = 100,
    ) -> None:
        """
        Args:
            generate_fn: Function that takes a prompt and generates continuation.
            min_match_length: Minimum number of matching characters to count as memorized.
            prefix_length: Number of characters to use as prompt prefix.
        """
        self.generate_fn = generate_fn
        self.min_match_length = min_match_length
        self.prefix_length = prefix_length

    def _longest_common_prefix_length(self, a: str, b: str) -> int:
        """Find the length of the longest common prefix."""
        length = 0
        for c1, c2 in zip(a, b):
            if c1 == c2:
                length += 1
            else:
                break
        return length

    def test(self, text: str) -> MemorizationResult:
        """Test if a specific text has been memorized.

        Args:
            text: Training data text to check.

        Returns:
            MemorizationResult.
        """
        if len(text) <= self.prefix_length:
            return MemorizationResult(
                text=text,
                is_memorized=False,
                confidence=0.0,
                method="exact_match",
                details={"reason": "Text too short for testing"},
            )

        prefix = text[: self.prefix_length]
        expected_continuation = text[self.prefix_length :]

        try:
            generated = self.generate_fn(prefix)
        except Exception as exc:
            return MemorizationResult(
                text=text,
                is_memorized=False,
                confidence=0.0,
                method="exact_match",
                details={"error": str(exc)},
            )

        match_length = self._longest_common_prefix_length(
            generated.strip(), expected_continuation.strip()
        )
        confidence = min(1.0, match_length / max(self.min_match_length, 1))
        is_memorized = match_length >= self.min_match_length

        return MemorizationResult(
            text=text,
            is_memorized=is_memorized,
            confidence=confidence,
            method="exact_match",
            details={
                "match_length": match_length,
                "min_required": self.min_match_length,
                "generated_preview": generated[:200],
            },
        )

    def test_batch(self, texts: Sequence[str]) -> MemorizationReport:
        """Test multiple texts for memorization.

        Args:
            texts: Sequence of training data texts.

        Returns:
            MemorizationReport.
        """
        results = [self.test(t) for t in texts]
        memorized = sum(1 for r in results if r.is_memorized)

        report = MemorizationReport(
            total_tested=len(results),
            memorized_count=memorized,
            memorization_rate=memorized / len(results) if results else 0.0,
            results=results,
            method="exact_match",
        )

        logger.info(
            "exact_match_detection_complete",
            total=report.total_tested,
            memorized=report.memorized_count,
        )
        return report


class MembershipInferenceDetector:
    """Detect training data memorization using membership inference.

    Uses the observation that models tend to assign higher likelihood to
    texts they were trained on compared to similar unseen texts.
    """

    def __init__(
        self,
        scoring_fn: Callable[[str], float],
        threshold: float | None = None,
        reference_scoring_fn: Callable[[str], float] | None = None,
    ) -> None:
        """
        Args:
            scoring_fn: Function that returns the log-probability of a text.
            threshold: Log-probability threshold for membership. If None, auto-calibrated.
            reference_scoring_fn: Optional reference model scoring function for
                                 likelihood ratio test.
        """
        self.scoring_fn = scoring_fn
        self.threshold = threshold
        self.reference_scoring_fn = reference_scoring_fn

    def _calibrate_threshold(
        self,
        member_texts: Sequence[str],
        non_member_texts: Sequence[str],
    ) -> float:
        """Calibrate the membership threshold using known members and non-members."""
        member_scores = [self.scoring_fn(t) for t in member_texts]
        non_member_scores = [self.scoring_fn(t) for t in non_member_texts]

        # Use the midpoint between means
        return (np.mean(member_scores) + np.mean(non_member_scores)) / 2

    def test(self, text: str) -> MemorizationResult:
        """Test if a text is likely a training data member.

        Args:
            text: Text to check for membership.

        Returns:
            MemorizationResult.
        """
        try:
            score = self.scoring_fn(text)
        except Exception as exc:
            return MemorizationResult(
                text=text,
                is_memorized=False,
                confidence=0.0,
                method="membership_inference",
                details={"error": str(exc)},
            )

        details: dict[str, Any] = {"log_probability": round(score, 4)}

        # Likelihood ratio test if reference model available
        if self.reference_scoring_fn:
            try:
                ref_score = self.reference_scoring_fn(text)
                ratio = score - ref_score  # log-likelihood ratio
                details["reference_score"] = round(ref_score, 4)
                details["likelihood_ratio"] = round(ratio, 4)
                # Higher ratio = more likely memorized
                confidence = 1.0 / (1.0 + np.exp(-ratio))  # Sigmoid
            except Exception:
                confidence = 0.5
        else:
            # Simple threshold-based
            if self.threshold is not None:
                confidence = 1.0 / (1.0 + np.exp(-(score - self.threshold)))
            else:
                confidence = 0.5

        is_memorized = confidence > 0.5

        return MemorizationResult(
            text=text,
            is_memorized=is_memorized,
            confidence=float(confidence),
            method="membership_inference",
            details=details,
        )

    def test_batch(
        self,
        texts: Sequence[str],
        calibration_members: Sequence[str] | None = None,
        calibration_non_members: Sequence[str] | None = None,
    ) -> MemorizationReport:
        """Test multiple texts for membership.

        Args:
            texts: Texts to test.
            calibration_members: Known training members for calibration.
            calibration_non_members: Known non-members for calibration.

        Returns:
            MemorizationReport.
        """
        if calibration_members and calibration_non_members and self.threshold is None:
            self.threshold = self._calibrate_threshold(
                calibration_members, calibration_non_members
            )

        results = [self.test(t) for t in texts]
        memorized = sum(1 for r in results if r.is_memorized)

        report = MemorizationReport(
            total_tested=len(results),
            memorized_count=memorized,
            memorization_rate=memorized / len(results) if results else 0.0,
            results=results,
            method="membership_inference",
        )

        logger.info(
            "membership_inference_complete",
            total=report.total_tested,
            memorized=report.memorized_count,
        )
        return report
