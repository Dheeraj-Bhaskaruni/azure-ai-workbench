"""Data quality scoring for text content."""

import math
import re
from collections import Counter
from dataclasses import dataclass

from langdetect import detect_langs, LangDetectException

from src.config.logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class QualityScore:
    """Quality assessment for a single text."""

    text_length_score: float
    language_confidence: float
    formatting_score: float
    information_density: float
    perplexity_score: float
    composite_score: float


class QualityScorer:
    """Score text quality using multiple heuristic signals."""

    def __init__(
        self,
        min_length: int = 50,
        max_length: int = 100_000,
        target_language: str = "en",
        weights: dict[str, float] | None = None,
    ) -> None:
        self.min_length = min_length
        self.max_length = max_length
        self.target_language = target_language
        self.weights = weights or {
            "text_length": 0.15,
            "language_confidence": 0.25,
            "formatting": 0.15,
            "information_density": 0.20,
            "perplexity": 0.25,
        }

    def _score_text_length(self, text: str) -> float:
        """Score based on text length (prefer medium-length texts)."""
        length = len(text)
        if length < self.min_length or length > self.max_length:
            return 0.0
        ideal_min, ideal_max = 200, 10_000
        if ideal_min <= length <= ideal_max:
            return 1.0
        if length < ideal_min:
            return length / ideal_min
        return max(0.0, 1.0 - (length - ideal_max) / (self.max_length - ideal_max))

    def _score_language_confidence(self, text: str) -> float:
        """Score based on language detection confidence."""
        try:
            langs = detect_langs(text)
            for lang in langs:
                if lang.lang == self.target_language:
                    return lang.prob
            return 0.0
        except LangDetectException:
            return 0.0

    def _score_formatting(self, text: str) -> float:
        """Score based on text formatting quality."""
        if not text:
            return 0.0
        alnum_count = sum(1 for c in text if c.isalnum() or c.isspace())
        alnum_ratio = alnum_count / len(text)
        lines = text.split("\n")
        non_empty = [l for l in lines if l.strip()]
        avg_line_len = sum(len(l) for l in non_empty) / len(non_empty) if non_empty else 0
        line_len_score = min(1.0, avg_line_len / 80) if avg_line_len > 10 else avg_line_len / 10
        has_sentences = bool(re.search(r"[.!?]\s", text))
        sentence_score = 1.0 if has_sentences else 0.5
        return (alnum_ratio + line_len_score + sentence_score) / 3

    def _score_information_density(self, text: str) -> float:
        """Score based on unique token ratio (type-token ratio)."""
        tokens = text.lower().split()
        if len(tokens) < 5:
            return 0.0
        unique_ratio = len(set(tokens)) / len(tokens)
        return min(1.0, unique_ratio * 1.5)

    def _score_perplexity(self, text: str) -> float:
        """Estimate perplexity using character-level n-gram model."""
        if len(text) < 20:
            return 0.0
        text_lower = text.lower()
        trigrams = [text_lower[i : i + 3] for i in range(len(text_lower) - 2)]
        counts = Counter(trigrams)
        total = len(trigrams)
        log_prob_sum = 0.0
        for count in counts.values():
            prob = count / total
            log_prob_sum += count * math.log2(prob)
        entropy = -log_prob_sum / total
        # Lower entropy (more predictable) = higher quality for natural language
        # Typical English text has entropy around 3-5 bits per character
        if 2.5 <= entropy <= 5.5:
            return 1.0
        if entropy < 2.5:
            return entropy / 2.5
        return max(0.0, 1.0 - (entropy - 5.5) / 4.5)

    def score(self, text: str) -> QualityScore:
        """Compute composite quality score for text."""
        scores = {
            "text_length": self._score_text_length(text),
            "language_confidence": self._score_language_confidence(text),
            "formatting": self._score_formatting(text),
            "information_density": self._score_information_density(text),
            "perplexity": self._score_perplexity(text),
        }
        composite = sum(scores[k] * self.weights[k] for k in scores)
        return QualityScore(
            text_length_score=scores["text_length"],
            language_confidence=scores["language_confidence"],
            formatting_score=scores["formatting"],
            information_density=scores["information_density"],
            perplexity_score=scores["perplexity"],
            composite_score=composite,
        )

    def score_batch(self, texts: list[str]) -> list[QualityScore]:
        """Score a batch of texts."""
        results = [self.score(text) for text in texts]
        avg = sum(r.composite_score for r in results) / len(results) if results else 0
        logger.info("quality_scored", count=len(texts), avg_score=round(avg, 3))
        return results

    def filter_by_quality(self, texts: list[str], threshold: float = 0.5) -> list[str]:
        """Filter texts by quality threshold."""
        scores = self.score_batch(texts)
        return [t for t, s in zip(texts, scores) if s.composite_score >= threshold]
