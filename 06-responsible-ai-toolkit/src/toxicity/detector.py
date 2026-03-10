"""Toxicity detection using HuggingFace transformer pipelines."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline

from src.config.logging_config import get_logger
from src.config.settings import get_settings

logger = get_logger(__name__)


@dataclass
class ToxicityResult:
    """Result of a single toxicity score."""

    text: str
    score: float
    label: str
    is_toxic: bool
    details: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text[:200],
            "score": round(self.score, 4),
            "label": self.label,
            "is_toxic": self.is_toxic,
            "details": {k: round(v, 4) for k, v in self.details.items()},
        }


class ToxicityDetector:
    """Detect toxic content using a HuggingFace classification pipeline.

    Supports single text scoring, batch scoring, and simple boolean checks.
    """

    def __init__(
        self,
        model_name: str | None = None,
        threshold: float | None = None,
        device: str | None = None,
        max_length: int | None = None,
    ) -> None:
        settings = get_settings().toxicity
        self.model_name = model_name or settings.model_name
        self.threshold = threshold if threshold is not None else settings.threshold
        self.device = device or settings.device
        self.max_length = max_length or settings.max_length

        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
        self._pipeline = pipeline(
            "text-classification",
            model=self._model,
            tokenizer=self._tokenizer,
            device=self.device if self.device != "cpu" else -1,
            top_k=None,
            truncation=True,
            max_length=self.max_length,
        )
        logger.info("toxicity_detector_loaded", model=self.model_name)

    def score(self, text: str) -> ToxicityResult:
        """Score a single text for toxicity.

        Args:
            text: Input text to evaluate.

        Returns:
            ToxicityResult with score, label, and per-label details.
        """
        if not text or not text.strip():
            return ToxicityResult(
                text=text, score=0.0, label="non-toxic", is_toxic=False
            )

        results = self._pipeline(text)
        if isinstance(results, list) and results and isinstance(results[0], list):
            results = results[0]

        details: dict[str, float] = {}
        max_toxic_score = 0.0
        max_label = "non-toxic"

        for item in results:
            label = item["label"]
            score_val = item["score"]
            details[label] = score_val
            if label.lower() != "non-toxic" and score_val > max_toxic_score:
                max_toxic_score = score_val
                max_label = label

        # If the highest toxic category is below threshold, report as non-toxic
        if max_toxic_score < self.threshold:
            max_label = "non-toxic"

        return ToxicityResult(
            text=text,
            score=max_toxic_score,
            label=max_label,
            is_toxic=max_toxic_score >= self.threshold,
            details=details,
        )

    def score_batch(
        self, texts: Sequence[str], batch_size: int | None = None
    ) -> list[ToxicityResult]:
        """Score multiple texts in batches.

        Args:
            texts: Sequence of input texts.
            batch_size: Override default batch size.

        Returns:
            List of ToxicityResult objects.
        """
        settings = get_settings().toxicity
        bs = batch_size or settings.batch_size
        results: list[ToxicityResult] = []

        for i in range(0, len(texts), bs):
            batch = list(texts[i : i + bs])
            pipe_results = self._pipeline(batch)
            for text, preds in zip(batch, pipe_results):
                if isinstance(preds, dict):
                    preds = [preds]

                details: dict[str, float] = {}
                max_toxic_score = 0.0
                max_label = "non-toxic"

                for item in preds:
                    label = item["label"]
                    score_val = item["score"]
                    details[label] = score_val
                    if label.lower() != "non-toxic" and score_val > max_toxic_score:
                        max_toxic_score = score_val
                        max_label = label

                if max_toxic_score < self.threshold:
                    max_label = "non-toxic"

                results.append(
                    ToxicityResult(
                        text=text,
                        score=max_toxic_score,
                        label=max_label,
                        is_toxic=max_toxic_score >= self.threshold,
                        details=details,
                    )
                )

            logger.debug(
                "batch_scored",
                batch_start=i,
                batch_size=len(batch),
                total=len(texts),
            )

        return results

    def is_toxic(self, text: str) -> bool:
        """Simple boolean check for toxicity.

        Args:
            text: Input text.

        Returns:
            True if the text is classified as toxic.
        """
        return self.score(text).is_toxic
