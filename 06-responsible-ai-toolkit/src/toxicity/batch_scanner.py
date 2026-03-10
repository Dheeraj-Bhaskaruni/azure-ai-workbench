"""Batch scanning for toxicity with parallel processing and reporting."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from src.config.logging_config import get_logger
from src.toxicity.detector import ToxicityDetector, ToxicityResult

logger = get_logger(__name__)


@dataclass
class ScanReport:
    """Aggregated report from a batch toxicity scan."""

    total_scanned: int = 0
    toxic_count: int = 0
    non_toxic_count: int = 0
    average_score: float = 0.0
    max_score: float = 0.0
    label_distribution: dict[str, int] = field(default_factory=dict)
    results: list[ToxicityResult] = field(default_factory=list)
    scan_duration_seconds: float = 0.0
    errors: list[dict[str, str]] = field(default_factory=list)

    @property
    def toxic_ratio(self) -> float:
        if self.total_scanned == 0:
            return 0.0
        return self.toxic_count / self.total_scanned

    def summary(self) -> dict[str, Any]:
        return {
            "total_scanned": self.total_scanned,
            "toxic_count": self.toxic_count,
            "non_toxic_count": self.non_toxic_count,
            "toxic_ratio": round(self.toxic_ratio, 4),
            "average_score": round(self.average_score, 4),
            "max_score": round(self.max_score, 4),
            "label_distribution": self.label_distribution,
            "scan_duration_seconds": round(self.scan_duration_seconds, 2),
            "error_count": len(self.errors),
        }

    def top_toxic(self, n: int = 10) -> list[dict[str, Any]]:
        """Return the n most toxic results."""
        sorted_results = sorted(self.results, key=lambda r: r.score, reverse=True)
        return [r.to_dict() for r in sorted_results[:n]]


class BatchScanner:
    """Scan large collections of text for toxicity using parallel processing.

    Supports custom pre/post-processing hooks and configurable concurrency.
    """

    def __init__(
        self,
        detector: ToxicityDetector | None = None,
        max_workers: int = 4,
        batch_size: int = 32,
        preprocessor: Callable[[str], str] | None = None,
    ) -> None:
        self.detector = detector or ToxicityDetector()
        self.max_workers = max_workers
        self.batch_size = batch_size
        self.preprocessor = preprocessor or (lambda x: x)

    def _process_chunk(
        self, chunk: list[str], chunk_idx: int
    ) -> tuple[list[ToxicityResult], list[dict[str, str]]]:
        """Process a single chunk of texts."""
        results: list[ToxicityResult] = []
        errors: list[dict[str, str]] = []

        try:
            processed = [self.preprocessor(t) for t in chunk]
            results = self.detector.score_batch(processed, batch_size=self.batch_size)
        except Exception as exc:
            logger.error("chunk_processing_error", chunk_idx=chunk_idx, error=str(exc))
            errors.append({"chunk": str(chunk_idx), "error": str(exc)})

        return results, errors

    def scan(
        self,
        texts: Sequence[str],
        parallel: bool = True,
    ) -> ScanReport:
        """Scan a collection of texts and produce an aggregated report.

        Args:
            texts: Sequence of text strings to scan.
            parallel: Whether to use thread-based parallelism.

        Returns:
            ScanReport with aggregated statistics and per-item results.
        """
        start = time.time()
        report = ScanReport()
        all_results: list[ToxicityResult] = []
        all_errors: list[dict[str, str]] = []

        # Split into chunks for parallel processing
        chunk_size = max(1, len(texts) // self.max_workers) if parallel else len(texts)
        chunks = [
            list(texts[i : i + chunk_size])
            for i in range(0, len(texts), chunk_size)
        ]

        if parallel and len(chunks) > 1:
            with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
                futures = {
                    executor.submit(self._process_chunk, chunk, idx): idx
                    for idx, chunk in enumerate(chunks)
                }
                for future in as_completed(futures):
                    chunk_results, chunk_errors = future.result()
                    all_results.extend(chunk_results)
                    all_errors.extend(chunk_errors)
        else:
            for idx, chunk in enumerate(chunks):
                chunk_results, chunk_errors = self._process_chunk(chunk, idx)
                all_results.extend(chunk_results)
                all_errors.extend(chunk_errors)

        # Aggregate
        report.total_scanned = len(all_results)
        report.results = all_results
        report.errors = all_errors

        if all_results:
            scores = [r.score for r in all_results]
            report.average_score = sum(scores) / len(scores)
            report.max_score = max(scores)
            report.toxic_count = sum(1 for r in all_results if r.is_toxic)
            report.non_toxic_count = report.total_scanned - report.toxic_count

            for r in all_results:
                report.label_distribution[r.label] = (
                    report.label_distribution.get(r.label, 0) + 1
                )

        report.scan_duration_seconds = time.time() - start
        logger.info(
            "batch_scan_complete",
            total=report.total_scanned,
            toxic=report.toxic_count,
            duration=report.scan_duration_seconds,
        )
        return report

    def scan_dataset(
        self,
        dataset: Any,
        text_column: str = "text",
        parallel: bool = True,
    ) -> ScanReport:
        """Scan a HuggingFace Dataset or pandas DataFrame.

        Args:
            dataset: A HF Dataset or pandas DataFrame.
            text_column: Column name containing text.
            parallel: Whether to use parallelism.

        Returns:
            ScanReport.
        """
        if hasattr(dataset, "to_list"):
            texts = dataset[text_column]
        elif hasattr(dataset, "tolist"):
            texts = dataset[text_column].tolist()
        else:
            texts = list(dataset[text_column])

        return self.scan(texts, parallel=parallel)
