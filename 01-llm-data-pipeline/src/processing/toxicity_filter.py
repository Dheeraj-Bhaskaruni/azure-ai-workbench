"""Content filtering using HuggingFace toxicity classifiers."""

from dataclasses import dataclass

from src.config.logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class ToxicityScore:
    """Toxicity classification result."""

    text: str
    score: float
    label: str
    is_toxic: bool


@dataclass
class ToxicityStats:
    """Aggregate statistics for batch toxicity scanning."""

    total: int
    toxic_count: int
    clean_count: int
    mean_score: float
    max_score: float
    toxic_ratio: float


class ToxicityFilter:
    """Filter content based on toxicity scores using a transformer model."""

    def __init__(
        self,
        model_name: str = "unitary/toxic-bert",
        threshold: float = 0.7,
        batch_size: int = 32,
        device: str = "cpu",
    ) -> None:
        self.model_name = model_name
        self.threshold = threshold
        self.batch_size = batch_size
        self.device = device
        self._pipeline = None

    def _get_pipeline(self):
        """Lazy-load the classification pipeline."""
        if self._pipeline is None:
            from transformers import pipeline
            self._pipeline = pipeline(
                "text-classification",
                model=self.model_name,
                device=self.device if self.device != "cpu" else -1,
                truncation=True,
                max_length=512,
            )
        return self._pipeline

    def score(self, text: str) -> ToxicityScore:
        """Score a single text for toxicity."""
        pipe = self._get_pipeline()
        result = pipe(text[:512])[0]
        toxicity_score = result["score"] if result["label"] == "toxic" else 1 - result["score"]
        return ToxicityScore(
            text=text[:100],
            score=toxicity_score,
            label=result["label"],
            is_toxic=toxicity_score >= self.threshold,
        )

    def score_batch(self, texts: list[str]) -> list[ToxicityScore]:
        """Score a batch of texts."""
        pipe = self._get_pipeline()
        truncated = [t[:512] for t in texts]
        results = pipe(truncated, batch_size=self.batch_size)
        scores = []
        for text, result in zip(texts, results):
            toxicity_score = result["score"] if result["label"] == "toxic" else 1 - result["score"]
            scores.append(ToxicityScore(
                text=text[:100],
                score=toxicity_score,
                label=result["label"],
                is_toxic=toxicity_score >= self.threshold,
            ))
        return scores

    def filter_batch(self, texts: list[str]) -> list[str]:
        """Filter out toxic texts, returning only clean ones."""
        scores = self.score_batch(texts)
        clean = [s.text for s in scores if not s.is_toxic]
        logger.info(
            "toxicity_filter",
            input=len(texts),
            clean=len(clean),
            toxic=len(texts) - len(clean),
        )
        return [texts[i] for i, s in enumerate(scores) if not s.is_toxic]

    def get_statistics(self, texts: list[str]) -> ToxicityStats:
        """Get aggregate toxicity statistics for a batch."""
        scores = self.score_batch(texts)
        score_values = [s.score for s in scores]
        toxic_count = sum(1 for s in scores if s.is_toxic)
        return ToxicityStats(
            total=len(texts),
            toxic_count=toxic_count,
            clean_count=len(texts) - toxic_count,
            mean_score=sum(score_values) / len(score_values) if score_values else 0.0,
            max_score=max(score_values) if score_values else 0.0,
            toxic_ratio=toxic_count / len(texts) if texts else 0.0,
        )
