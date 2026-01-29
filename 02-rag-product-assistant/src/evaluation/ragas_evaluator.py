"""RAGAS-style evaluation metrics: faithfulness, answer relevance, context precision/recall."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from src.config.logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class RAGASample:
    """A single sample for RAGAS-style evaluation."""

    query: str
    answer: str
    contexts: list[str]
    ground_truth: str = ""


@dataclass
class RAGASMetrics:
    """RAGAS-style evaluation metrics."""

    faithfulness: float = 0.0
    answer_relevancy: float = 0.0
    context_precision: float = 0.0
    context_recall: float = 0.0
    overall_score: float = 0.0
    num_samples: int = 0
    per_sample: list[dict[str, Any]] = field(default_factory=list)


class RAGASEvaluator:
    """RAGAS-inspired evaluator using token overlap heuristics.

    Provides faithfulness, answer relevancy, context precision, and context recall
    without requiring external LLM calls (pure heuristic mode).
    """

    def __init__(self, min_token_length: int = 4) -> None:
        """Initialize the evaluator.

        Args:
            min_token_length: Minimum token length for overlap calculations.
        """
        self._min_token_length = min_token_length

    def _tokenize(self, text: str) -> set[str]:
        """Extract substantive tokens from text."""
        return set(re.findall(rf"\w{{{self._min_token_length},}}", text.lower()))

    def evaluate(self, samples: list[RAGASample]) -> RAGASMetrics:
        """Evaluate a set of RAGAS samples.

        Args:
            samples: List of RAGASample objects.

        Returns:
            Aggregated RAGASMetrics.
        """
        if not samples:
            return RAGASMetrics()

        faith_sum = 0.0
        relevancy_sum = 0.0
        precision_sum = 0.0
        recall_sum = 0.0
        per_sample: list[dict[str, Any]] = []

        for sample in samples:
            faith = self._faithfulness(sample.answer, sample.contexts)
            relevancy = self._answer_relevancy(sample.query, sample.answer)
            precision = self._context_precision(sample.query, sample.contexts, sample.ground_truth)
            recall = self._context_recall(sample.contexts, sample.ground_truth)

            faith_sum += faith
            relevancy_sum += relevancy
            precision_sum += precision
            recall_sum += recall

            per_sample.append({
                "query": sample.query,
                "faithfulness": faith,
                "answer_relevancy": relevancy,
                "context_precision": precision,
                "context_recall": recall,
            })

        n = len(samples)
        avg_faith = faith_sum / n
        avg_rel = relevancy_sum / n
        avg_prec = precision_sum / n
        avg_recall = recall_sum / n
        overall = (avg_faith + avg_rel + avg_prec + avg_recall) / 4.0

        logger.info(
            "ragas_evaluation_complete",
            samples=n,
            faithfulness=avg_faith,
            relevancy=avg_rel,
            precision=avg_prec,
            recall=avg_recall,
        )

        return RAGASMetrics(
            faithfulness=avg_faith,
            answer_relevancy=avg_rel,
            context_precision=avg_prec,
            context_recall=avg_recall,
            overall_score=overall,
            num_samples=n,
            per_sample=per_sample,
        )

    def _faithfulness(self, answer: str, contexts: list[str]) -> float:
        """Measure how grounded the answer is in the provided contexts.

        Computes the fraction of answer tokens that appear in at least one context.

        Args:
            answer: Generated answer.
            contexts: Retrieved context passages.

        Returns:
            Faithfulness score between 0 and 1.
        """
        answer_tokens = self._tokenize(answer)
        if not answer_tokens:
            return 1.0

        context_tokens: set[str] = set()
        for ctx in contexts:
            context_tokens |= self._tokenize(ctx)

        return len(answer_tokens & context_tokens) / len(answer_tokens)

    def _answer_relevancy(self, query: str, answer: str) -> float:
        """Measure how relevant the answer is to the query.

        Uses bidirectional token overlap.

        Args:
            query: User query.
            answer: Generated answer.

        Returns:
            Relevancy score between 0 and 1.
        """
        query_tokens = self._tokenize(query)
        answer_tokens = self._tokenize(answer)

        if not query_tokens or not answer_tokens:
            return 0.0

        overlap = query_tokens & answer_tokens
        # Weighted average of precision and recall
        precision = len(overlap) / len(answer_tokens) if answer_tokens else 0.0
        recall = len(overlap) / len(query_tokens) if query_tokens else 0.0

        if precision + recall == 0:
            return 0.0
        return 2 * precision * recall / (precision + recall)

    def _context_precision(self, query: str, contexts: list[str], ground_truth: str) -> float:
        """Measure precision of retrieved contexts with respect to the query and ground truth.

        A context is "relevant" if it shares tokens with both query and ground truth.

        Args:
            query: User query.
            contexts: Retrieved context passages.
            ground_truth: Expected answer text.

        Returns:
            Context precision score between 0 and 1.
        """
        if not contexts:
            return 0.0

        query_tokens = self._tokenize(query)
        gt_tokens = self._tokenize(ground_truth) if ground_truth else query_tokens

        relevant_count = 0
        weighted_sum = 0.0

        for rank, ctx in enumerate(contexts, 1):
            ctx_tokens = self._tokenize(ctx)
            if not ctx_tokens:
                continue
            overlap_query = len(query_tokens & ctx_tokens) / len(query_tokens) if query_tokens else 0.0
            overlap_gt = len(gt_tokens & ctx_tokens) / len(gt_tokens) if gt_tokens else 0.0
            combined = (overlap_query + overlap_gt) / 2.0
            if combined > 0.2:
                relevant_count += 1
                weighted_sum += relevant_count / rank

        return weighted_sum / len(contexts) if contexts else 0.0

    def _context_recall(self, contexts: list[str], ground_truth: str) -> float:
        """Measure recall of contexts with respect to the ground truth.

        What fraction of ground truth tokens appear in at least one context.

        Args:
            contexts: Retrieved context passages.
            ground_truth: Expected answer text.

        Returns:
            Context recall score between 0 and 1.
        """
        if not ground_truth:
            return 1.0

        gt_tokens = self._tokenize(ground_truth)
        if not gt_tokens:
            return 1.0

        context_tokens: set[str] = set()
        for ctx in contexts:
            context_tokens |= self._tokenize(ctx)

        return len(gt_tokens & context_tokens) / len(gt_tokens)
