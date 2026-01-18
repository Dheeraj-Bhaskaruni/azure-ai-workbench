"""Benchmark suite runner for LLM evaluation."""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable

from src.config.logging_config import get_logger
from src.evaluation.metrics import bleu_score, exact_match, f1_token, rouge_scores

logger = get_logger(__name__)


class BenchmarkType(str, Enum):
    QA = "qa"
    SUMMARIZATION = "summarization"
    CLASSIFICATION = "classification"
    GENERATION = "generation"


@dataclass
class BenchmarkResult:
    """Result of a single benchmark evaluation."""

    benchmark_name: str
    benchmark_type: BenchmarkType
    metrics: dict[str, float]
    num_samples: int
    details: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class BenchmarkSuiteResult:
    """Result of running the full benchmark suite."""

    results: list[BenchmarkResult]
    aggregate_score: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "aggregate_score": self.aggregate_score,
            "benchmarks": {
                r.benchmark_name: r.metrics for r in self.results
            },
        }


class Benchmark:
    """A single benchmark definition."""

    def __init__(
        self,
        name: str,
        benchmark_type: BenchmarkType,
        dataset: list[dict[str, Any]],
        metric_fns: dict[str, Callable],
    ) -> None:
        self.name = name
        self.benchmark_type = benchmark_type
        self.dataset = dataset
        self.metric_fns = metric_fns

    def evaluate(self, predict_fn: Callable[[str], str]) -> BenchmarkResult:
        """Run benchmark with a prediction function."""
        all_scores: dict[str, list[float]] = {name: [] for name in self.metric_fns}
        details = []

        for sample in self.dataset:
            prediction = predict_fn(sample["input"])
            reference = sample["reference"]
            sample_scores = {}
            for metric_name, metric_fn in self.metric_fns.items():
                score = metric_fn(prediction, reference)
                all_scores[metric_name].append(score)
                sample_scores[metric_name] = score
            details.append({
                "input": sample["input"][:100],
                "prediction": prediction[:100],
                "reference": reference[:100],
                "scores": sample_scores,
            })

        avg_metrics = {
            name: sum(scores) / len(scores) if scores else 0.0
            for name, scores in all_scores.items()
        }
        logger.info("benchmark_complete", name=self.name, metrics=avg_metrics)
        return BenchmarkResult(
            benchmark_name=self.name,
            benchmark_type=self.benchmark_type,
            metrics=avg_metrics,
            num_samples=len(self.dataset),
            details=details,
        )


class BenchmarkSuite:
    """Suite of benchmarks for comprehensive LLM evaluation."""

    def __init__(self) -> None:
        self.benchmarks: dict[str, Benchmark] = {}

    def register_benchmark(self, benchmark: Benchmark) -> None:
        self.benchmarks[benchmark.name] = benchmark

    def register_qa_benchmark(self, name: str, dataset: list[dict[str, Any]]) -> None:
        self.register_benchmark(Benchmark(
            name=name,
            benchmark_type=BenchmarkType.QA,
            dataset=dataset,
            metric_fns={"exact_match": exact_match, "f1": f1_token},
        ))

    def register_summarization_benchmark(self, name: str, dataset: list[dict[str, Any]]) -> None:
        def rouge_f1(pred: str, ref: str) -> float:
            return rouge_scores(pred, ref)["rougeL"]

        self.register_benchmark(Benchmark(
            name=name,
            benchmark_type=BenchmarkType.SUMMARIZATION,
            dataset=dataset,
            metric_fns={"rougeL": rouge_f1},
        ))

    def register_generation_benchmark(self, name: str, dataset: list[dict[str, Any]]) -> None:
        def bleu(pred: str, ref: str) -> float:
            return bleu_score(pred, [ref])

        self.register_benchmark(Benchmark(
            name=name,
            benchmark_type=BenchmarkType.GENERATION,
            dataset=dataset,
            metric_fns={"bleu": bleu},
        ))

    def run_all(self, predict_fn: Callable[[str], str]) -> BenchmarkSuiteResult:
        """Run all registered benchmarks."""
        results = []
        for benchmark in self.benchmarks.values():
            result = benchmark.evaluate(predict_fn)
            results.append(result)

        # Aggregate: average of primary metric per benchmark
        scores = []
        for r in results:
            primary = list(r.metrics.values())[0] if r.metrics else 0.0
            scores.append(primary)
        aggregate = sum(scores) / len(scores) if scores else 0.0

        logger.info("suite_complete", benchmarks=len(results), aggregate_score=aggregate)
        return BenchmarkSuiteResult(results=results, aggregate_score=aggregate)

    def run_single(self, name: str, predict_fn: Callable[[str], str]) -> BenchmarkResult:
        """Run a single benchmark by name."""
        if name not in self.benchmarks:
            raise ValueError(f"Benchmark '{name}' not found")
        return self.benchmarks[name].evaluate(predict_fn)
