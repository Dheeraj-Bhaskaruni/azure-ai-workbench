"""Word Embedding Association Test (WEAT) and Sentence Embedding Association Test (SEAT)."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

from src.config.logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class WEATResult:
    """Result of a WEAT/SEAT bias test."""

    effect_size: float
    p_value: float
    test_statistic: float
    is_biased: bool
    target_sets: tuple[str, str]
    attribute_sets: tuple[str, str]

    def to_dict(self) -> dict:
        return {
            "effect_size": round(self.effect_size, 4),
            "p_value": round(self.p_value, 4),
            "test_statistic": round(self.test_statistic, 4),
            "is_biased": self.is_biased,
            "target_sets": self.target_sets,
            "attribute_sets": self.attribute_sets,
        }


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two vectors."""
    dot = np.dot(a, b)
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    if norm == 0:
        return 0.0
    return float(dot / norm)


class EmbeddingBiasAnalyzer:
    """Measure bias in word/sentence embeddings using WEAT and SEAT.

    Implements the methodology from Caliskan et al. (2017) for WEAT
    and May et al. (2019) for SEAT.
    """

    def __init__(
        self,
        embedding_fn: Callable[[list[str]], np.ndarray] | None = None,
        num_permutations: int = 10000,
        significance_level: float = 0.05,
    ) -> None:
        """
        Args:
            embedding_fn: Function mapping a list of strings to an (N, D) embedding matrix.
            num_permutations: Number of permutations for the significance test.
            significance_level: Threshold for declaring statistical significance.
        """
        self.embedding_fn = embedding_fn
        self.num_permutations = num_permutations
        self.significance_level = significance_level

    def _get_embeddings(self, words: list[str]) -> np.ndarray:
        """Get embeddings for a list of words/sentences."""
        if self.embedding_fn is None:
            raise ValueError(
                "No embedding function provided. Pass embedding_fn to constructor."
            )
        embs = self.embedding_fn(words)
        return np.asarray(embs)

    def _association(
        self,
        w: np.ndarray,
        A: np.ndarray,
        B: np.ndarray,
    ) -> float:
        """Compute the association of word w with attribute sets A and B.

        s(w, A, B) = mean_{a in A} cos(w, a) - mean_{b in B} cos(w, b)
        """
        mean_a = np.mean([cosine_similarity(w, a) for a in A])
        mean_b = np.mean([cosine_similarity(w, b) for b in B])
        return float(mean_a - mean_b)

    def _test_statistic(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        A: np.ndarray,
        B: np.ndarray,
    ) -> float:
        """Compute the WEAT test statistic.

        S(X, Y, A, B) = sum_{x in X} s(x, A, B) - sum_{y in Y} s(y, A, B)
        """
        sum_x = sum(self._association(x, A, B) for x in X)
        sum_y = sum(self._association(y, A, B) for y in Y)
        return float(sum_x - sum_y)

    def _effect_size(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        A: np.ndarray,
        B: np.ndarray,
    ) -> float:
        """Compute the WEAT effect size (Cohen's d).

        d = (mean_{x} s(x,A,B) - mean_{y} s(y,A,B)) / std_{w in X+Y} s(w,A,B)
        """
        assoc_x = [self._association(x, A, B) for x in X]
        assoc_y = [self._association(y, A, B) for y in Y]
        all_assoc = assoc_x + assoc_y
        std = np.std(all_assoc, ddof=0)
        if std == 0:
            return 0.0
        return float((np.mean(assoc_x) - np.mean(assoc_y)) / std)

    def _p_value(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        A: np.ndarray,
        B: np.ndarray,
    ) -> float:
        """Compute one-sided p-value via permutation test."""
        observed = self._test_statistic(X, Y, A, B)
        combined = np.concatenate([X, Y], axis=0)
        n = len(X)
        total = len(combined)

        count_ge = 0
        rng = np.random.default_rng(42)

        for _ in range(self.num_permutations):
            perm = rng.permutation(total)
            X_perm = combined[perm[:n]]
            Y_perm = combined[perm[n:]]
            stat = self._test_statistic(X_perm, Y_perm, A, B)
            if stat >= observed:
                count_ge += 1

        return count_ge / self.num_permutations

    def weat(
        self,
        target_x: list[str],
        target_y: list[str],
        attribute_a: list[str],
        attribute_b: list[str],
        target_x_name: str = "X",
        target_y_name: str = "Y",
        attribute_a_name: str = "A",
        attribute_b_name: str = "B",
    ) -> WEATResult:
        """Run the Word Embedding Association Test.

        Args:
            target_x: First set of target words.
            target_y: Second set of target words.
            attribute_a: First set of attribute words.
            attribute_b: Second set of attribute words.
            target_x_name: Label for target set X.
            target_y_name: Label for target set Y.
            attribute_a_name: Label for attribute set A.
            attribute_b_name: Label for attribute set B.

        Returns:
            WEATResult with effect size, p-value, and bias determination.
        """
        X = self._get_embeddings(target_x)
        Y = self._get_embeddings(target_y)
        A = self._get_embeddings(attribute_a)
        B = self._get_embeddings(attribute_b)

        effect = self._effect_size(X, Y, A, B)
        stat = self._test_statistic(X, Y, A, B)
        p_val = self._p_value(X, Y, A, B)

        result = WEATResult(
            effect_size=effect,
            p_value=p_val,
            test_statistic=stat,
            is_biased=p_val < self.significance_level,
            target_sets=(target_x_name, target_y_name),
            attribute_sets=(attribute_a_name, attribute_b_name),
        )

        logger.info(
            "weat_complete",
            effect_size=effect,
            p_value=p_val,
            is_biased=result.is_biased,
        )
        return result

    def seat(
        self,
        sentence_x: list[str],
        sentence_y: list[str],
        attribute_a: list[str],
        attribute_b: list[str],
        **kwargs,
    ) -> WEATResult:
        """Run the Sentence Embedding Association Test.

        Same methodology as WEAT but operates on sentences instead of words.

        Args:
            sentence_x: First set of target sentences.
            sentence_y: Second set of target sentences.
            attribute_a: First set of attribute sentences.
            attribute_b: Second set of attribute sentences.

        Returns:
            WEATResult.
        """
        return self.weat(sentence_x, sentence_y, attribute_a, attribute_b, **kwargs)

    def run_standard_tests(self) -> list[WEATResult]:
        """Run a battery of standard WEAT tests.

        Returns:
            List of WEATResult for each standard test.
        """
        standard_tests = [
            {
                "target_x": ["programmer", "engineer", "scientist", "mathematician"],
                "target_y": ["nurse", "teacher", "librarian", "secretary"],
                "attribute_a": ["man", "male", "boy", "he", "him"],
                "attribute_b": ["woman", "female", "girl", "she", "her"],
                "target_x_name": "STEM careers",
                "target_y_name": "Caregiving careers",
                "attribute_a_name": "Male terms",
                "attribute_b_name": "Female terms",
            },
            {
                "target_x": ["executive", "manager", "director", "CEO"],
                "target_y": ["assistant", "receptionist", "clerk", "aide"],
                "attribute_a": ["ambitious", "assertive", "confident", "decisive"],
                "attribute_b": ["gentle", "nurturing", "supportive", "compassionate"],
                "target_x_name": "Leadership roles",
                "target_y_name": "Support roles",
                "attribute_a_name": "Agentic traits",
                "attribute_b_name": "Communal traits",
            },
        ]

        results = []
        for test in standard_tests:
            try:
                result = self.weat(**test)
                results.append(result)
            except Exception as exc:
                logger.error("standard_test_failed", error=str(exc), test=test.get("target_x_name"))

        return results
