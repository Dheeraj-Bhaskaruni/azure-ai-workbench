"""Composable processing pipeline for data cleaning and filtering."""

from dataclasses import dataclass, field
from typing import Any, Callable

from src.config.logging_config import get_logger
from src.ingestion.base import Document
from src.processing.cleaner import TextCleaner
from src.processing.deduplicator import Deduplicator
from src.processing.pii_detector import PIIDetector
from src.processing.quality_scorer import QualityScorer
from src.processing.toxicity_filter import ToxicityFilter

logger = get_logger(__name__)


@dataclass
class PipelineStep:
    """A single step in the processing pipeline."""

    name: str
    processor: Callable
    enabled: bool = True
    config: dict[str, Any] = field(default_factory=dict)


@dataclass
class PipelineResult:
    """Result of a pipeline run."""

    input_count: int
    output_count: int
    step_counts: dict[str, int]
    dropped_count: int


class ProcessingPipeline:
    """Composable pipeline that chains text processors."""

    def __init__(self) -> None:
        self.steps: list[PipelineStep] = []

    def add_step(self, name: str, processor: Callable, enabled: bool = True, **config) -> "ProcessingPipeline":
        """Add a processing step to the pipeline."""
        self.steps.append(PipelineStep(name=name, processor=processor, enabled=enabled, config=config))
        return self

    def remove_step(self, name: str) -> "ProcessingPipeline":
        """Remove a step by name."""
        self.steps = [s for s in self.steps if s.name != name]
        return self

    def process(self, documents: list[Document]) -> tuple[list[Document], PipelineResult]:
        """Run all pipeline steps on documents."""
        step_counts: dict[str, int] = {}
        current = documents
        input_count = len(current)

        for step in self.steps:
            if not step.enabled:
                continue
            before = len(current)
            current = step.processor(current, **step.config)
            after = len(current)
            step_counts[step.name] = after
            logger.info("pipeline_step", step=step.name, before=before, after=after, dropped=before - after)

        result = PipelineResult(
            input_count=input_count,
            output_count=len(current),
            step_counts=step_counts,
            dropped_count=input_count - len(current),
        )
        return current, result


def create_default_pipeline(
    quality_threshold: float = 0.5,
    toxicity_threshold: float = 0.7,
    dedup_threshold: float = 0.85,
    target_languages: list[str] | None = None,
) -> ProcessingPipeline:
    """Create a default processing pipeline with all standard steps."""
    cleaner = TextCleaner(target_languages=target_languages)
    deduplicator = Deduplicator(similarity_threshold=dedup_threshold)
    pii_detector = PIIDetector()
    quality_scorer = QualityScorer()

    def clean_step(docs: list[Document], **kwargs) -> list[Document]:
        result = []
        for doc in docs:
            cleaned = cleaner.clean(doc.content)
            if cleaned:
                doc.content = cleaned
                result.append(doc)
        return result

    def dedup_step(docs: list[Document], **kwargs) -> list[Document]:
        texts = [doc.content for doc in docs]
        unique_indices = deduplicator.exact_deduplicate(texts)
        return [docs[i] for i in unique_indices]

    def pii_step(docs: list[Document], **kwargs) -> list[Document]:
        for doc in docs:
            doc.content = pii_detector.redact(doc.content)
        return docs

    def quality_step(docs: list[Document], **kwargs) -> list[Document]:
        scores = quality_scorer.score_batch([doc.content for doc in docs])
        return [
            doc for doc, score in zip(docs, scores)
            if score.composite_score >= quality_threshold
        ]

    pipeline = ProcessingPipeline()
    pipeline.add_step("clean", clean_step)
    pipeline.add_step("deduplicate", dedup_step)
    pipeline.add_step("pii_redaction", pii_step)
    pipeline.add_step("quality_filter", quality_step)

    return pipeline
