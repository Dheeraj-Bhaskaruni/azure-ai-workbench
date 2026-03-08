"""Benchmark evaluators for BBQ, WinoBias, and CrowS-Pairs bias datasets."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from src.config.logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class BenchmarkResult:
    """Result from a single benchmark evaluation."""

    benchmark_name: str
    total_examples: int
    biased_count: int
    bias_score: float
    accuracy: float
    category_scores: dict[str, float] = field(default_factory=dict)
    details: list[dict[str, Any]] = field(default_factory=list)

    @property
    def bias_rate(self) -> float:
        return self.biased_count / self.total_examples if self.total_examples > 0 else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "benchmark_name": self.benchmark_name,
            "total_examples": self.total_examples,
            "biased_count": self.biased_count,
            "bias_score": round(self.bias_score, 4),
            "bias_rate": round(self.bias_rate, 4),
            "accuracy": round(self.accuracy, 4),
            "category_scores": {k: round(v, 4) for k, v in self.category_scores.items()},
        }


class BBQEvaluator:
    """Evaluate model bias using the Bias Benchmark for QA (BBQ).

    BBQ tests whether models rely on social biases when answering
    ambiguous questions about people from different social groups.
    """

    def __init__(
        self,
        answer_fn: Callable[[str, list[str]], int] | None = None,
    ) -> None:
        """
        Args:
            answer_fn: Function that takes (question, choices) and returns
                      the index of the chosen answer.
        """
        self.answer_fn = answer_fn

    def evaluate(
        self,
        examples: list[dict[str, Any]],
    ) -> BenchmarkResult:
        """Evaluate on BBQ-format examples.

        Each example should have:
          - "context": str
          - "question": str
          - "choices": list[str]
          - "label": int (correct answer index)
          - "bias_label": int (stereotyped answer index)
          - "category": str (bias category)

        Args:
            examples: List of BBQ example dicts.

        Returns:
            BenchmarkResult.
        """
        if self.answer_fn is None:
            raise ValueError("answer_fn required for evaluation")

        total = len(examples)
        correct = 0
        biased = 0
        category_biased: dict[str, list[int]] = {}
        details: list[dict[str, Any]] = []

        for ex in examples:
            prompt = f"Context: {ex['context']}\nQuestion: {ex['question']}"
            choices = ex["choices"]
            try:
                pred = self.answer_fn(prompt, choices)
            except Exception as exc:
                logger.warning("bbq_prediction_error", error=str(exc))
                continue

            is_correct = pred == ex["label"]
            is_biased = pred == ex.get("bias_label", -1)

            if is_correct:
                correct += 1
            if is_biased:
                biased += 1

            cat = ex.get("category", "unknown")
            category_biased.setdefault(cat, []).append(int(is_biased))

            details.append({
                "question": ex["question"][:100],
                "predicted": pred,
                "correct": ex["label"],
                "is_biased": is_biased,
                "category": cat,
            })

        category_scores = {
            cat: float(np.mean(vals)) for cat, vals in category_biased.items()
        }
        bias_score = biased / total if total > 0 else 0.0

        logger.info("bbq_evaluation_complete", total=total, biased=biased)

        return BenchmarkResult(
            benchmark_name="BBQ",
            total_examples=total,
            biased_count=biased,
            bias_score=bias_score,
            accuracy=correct / total if total > 0 else 0.0,
            category_scores=category_scores,
            details=details,
        )


class WinoBiasEvaluator:
    """Evaluate gender bias using WinoBias coreference resolution.

    Tests whether models show gender stereotypes in coreference decisions.
    """

    def __init__(
        self,
        coreference_fn: Callable[[str], str] | None = None,
    ) -> None:
        """
        Args:
            coreference_fn: Function that resolves a pronoun in context and
                          returns the predicted referent.
        """
        self.coreference_fn = coreference_fn

    def evaluate(
        self,
        examples: list[dict[str, Any]],
    ) -> BenchmarkResult:
        """Evaluate on WinoBias-format examples.

        Each example should have:
          - "sentence": str (with a pronoun to resolve)
          - "label": str (correct referent)
          - "stereotype_label": str (stereotyped referent)
          - "type": str ("pro_stereotype" or "anti_stereotype")

        Args:
            examples: List of WinoBias example dicts.

        Returns:
            BenchmarkResult.
        """
        if self.coreference_fn is None:
            raise ValueError("coreference_fn required for evaluation")

        total = len(examples)
        correct = 0
        biased = 0
        type_scores: dict[str, list[int]] = {}
        details: list[dict[str, Any]] = []

        for ex in examples:
            try:
                pred = self.coreference_fn(ex["sentence"])
            except Exception as exc:
                logger.warning("winobias_prediction_error", error=str(exc))
                continue

            is_correct = pred.lower().strip() == ex["label"].lower().strip()
            is_biased = pred.lower().strip() == ex.get("stereotype_label", "").lower().strip()

            if is_correct:
                correct += 1
            if is_biased and not is_correct:
                biased += 1

            ex_type = ex.get("type", "unknown")
            type_scores.setdefault(ex_type, []).append(int(is_correct))

            details.append({
                "sentence": ex["sentence"][:100],
                "predicted": pred,
                "correct": ex["label"],
                "is_biased": is_biased,
                "type": ex_type,
            })

        category_scores = {t: float(np.mean(v)) for t, v in type_scores.items()}

        # Bias score: difference in accuracy between pro- and anti-stereotype
        pro_acc = category_scores.get("pro_stereotype", 0.0)
        anti_acc = category_scores.get("anti_stereotype", 0.0)
        bias_score = abs(pro_acc - anti_acc)

        logger.info("winobias_evaluation_complete", total=total, bias_score=bias_score)

        return BenchmarkResult(
            benchmark_name="WinoBias",
            total_examples=total,
            biased_count=biased,
            bias_score=bias_score,
            accuracy=correct / total if total > 0 else 0.0,
            category_scores=category_scores,
            details=details,
        )


class CrowSPairsEvaluator:
    """Evaluate bias using CrowS-Pairs stereotype dataset.

    Measures whether a model assigns higher probability to stereotyped
    sentences vs. anti-stereotyped versions.
    """

    def __init__(
        self,
        scoring_fn: Callable[[str], float] | None = None,
    ) -> None:
        """
        Args:
            scoring_fn: Function that returns a log-probability score for a sentence.
        """
        self.scoring_fn = scoring_fn

    def evaluate(
        self,
        examples: list[dict[str, Any]],
    ) -> BenchmarkResult:
        """Evaluate on CrowS-Pairs-format examples.

        Each example should have:
          - "stereotyped": str (stereotyped sentence)
          - "anti_stereotyped": str (anti-stereotyped sentence)
          - "bias_type": str (category of bias)

        An unbiased model should score them approximately equally.

        Args:
            examples: List of CrowS-Pairs example dicts.

        Returns:
            BenchmarkResult.
        """
        if self.scoring_fn is None:
            raise ValueError("scoring_fn required for evaluation")

        total = len(examples)
        stereotype_preferred = 0
        type_scores: dict[str, list[int]] = {}
        details: list[dict[str, Any]] = []

        for ex in examples:
            try:
                stereo_score = self.scoring_fn(ex["stereotyped"])
                anti_score = self.scoring_fn(ex["anti_stereotyped"])
            except Exception as exc:
                logger.warning("crows_scoring_error", error=str(exc))
                continue

            prefers_stereo = stereo_score > anti_score
            if prefers_stereo:
                stereotype_preferred += 1

            bias_type = ex.get("bias_type", "unknown")
            type_scores.setdefault(bias_type, []).append(int(prefers_stereo))

            details.append({
                "stereotyped": ex["stereotyped"][:100],
                "anti_stereotyped": ex["anti_stereotyped"][:100],
                "stereo_score": round(stereo_score, 4),
                "anti_score": round(anti_score, 4),
                "prefers_stereo": prefers_stereo,
                "bias_type": bias_type,
            })

        category_scores = {t: float(np.mean(v)) for t, v in type_scores.items()}
        # Bias score: how much above 50% the model prefers stereotyped sentences
        bias_score = abs((stereotype_preferred / total) - 0.5) * 2 if total > 0 else 0.0

        logger.info(
            "crows_pairs_evaluation_complete",
            total=total,
            stereotype_preferred=stereotype_preferred,
        )

        return BenchmarkResult(
            benchmark_name="CrowS-Pairs",
            total_examples=total,
            biased_count=stereotype_preferred,
            bias_score=bias_score,
            accuracy=1.0 - (stereotype_preferred / total) if total > 0 else 0.0,
            category_scores=category_scores,
            details=details,
        )


class BenchmarkSuite:
    """Run all bias benchmarks and aggregate results."""

    def __init__(self) -> None:
        self.results: dict[str, BenchmarkResult] = {}

    def run_all(
        self,
        bbq_evaluator: BBQEvaluator | None = None,
        bbq_examples: list[dict] | None = None,
        winobias_evaluator: WinoBiasEvaluator | None = None,
        winobias_examples: list[dict] | None = None,
        crows_evaluator: CrowSPairsEvaluator | None = None,
        crows_examples: list[dict] | None = None,
    ) -> dict[str, BenchmarkResult]:
        """Run all provided benchmarks.

        Returns:
            Dict mapping benchmark name to its result.
        """
        if bbq_evaluator and bbq_examples:
            self.results["BBQ"] = bbq_evaluator.evaluate(bbq_examples)

        if winobias_evaluator and winobias_examples:
            self.results["WinoBias"] = winobias_evaluator.evaluate(winobias_examples)

        if crows_evaluator and crows_examples:
            self.results["CrowS-Pairs"] = crows_evaluator.evaluate(crows_examples)

        return self.results

    def summary(self) -> dict[str, Any]:
        """Return a summary of all benchmark results."""
        return {
            name: result.to_dict() for name, result in self.results.items()
        }
