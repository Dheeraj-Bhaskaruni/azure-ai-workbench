"""RAG evaluation metrics: Recall@K, MRR, NDCG, and faithfulness."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from src.config.logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class EvalSample:
    """A single evaluation sample."""

    query: str
    expected_doc_ids: list[str]
    retrieved_doc_ids: list[str]
    expected_answer: str = ""
    generated_answer: str = ""
    context: str = ""


@dataclass
class EvalMetrics:
    """Aggregated evaluation metrics."""

    recall_at_k: dict[int, float] = field(default_factory=dict)
    mrr: float = 0.0
    ndcg_at_k: dict[int, float] = field(default_factory=dict)
    faithfulness: float = 0.0
    num_samples: int = 0
    per_sample: list[dict[str, Any]] = field(default_factory=list)


class RAGEvaluator:
    """Evaluates RAG pipeline performance on retrieval and generation quality."""

    def __init__(self, k_values: list[int] | None = None) -> None:
        """Initialize evaluator.

        Args:
            k_values: List of k values for Recall@K and NDCG@K.
        """
        self.k_values = k_values or [1, 3, 5, 10]

    def evaluate(self, samples: list[EvalSample]) -> EvalMetrics:
        """Run evaluation on a set of samples.

        Args:
            samples: List of EvalSample with queries, expected IDs, and retrieved IDs.

        Returns:
            Aggregated EvalMetrics.
        """
        if not samples:
            return EvalMetrics()

        recall_sums: dict[int, float] = {k: 0.0 for k in self.k_values}
        ndcg_sums: dict[int, float] = {k: 0.0 for k in self.k_values}
        mrr_sum = 0.0
        faith_sum = 0.0
        per_sample: list[dict[str, Any]] = []

        for sample in samples:
            sample_metrics: dict[str, Any] = {"query": sample.query}

            # Recall@K
            for k in self.k_values:
                recall = self._recall_at_k(sample.expected_doc_ids, sample.retrieved_doc_ids, k)
                recall_sums[k] += recall
                sample_metrics[f"recall@{k}"] = recall

            # MRR
            mrr = self._mean_reciprocal_rank(sample.expected_doc_ids, sample.retrieved_doc_ids)
            mrr_sum += mrr
            sample_metrics["mrr"] = mrr

            # NDCG@K
            for k in self.k_values:
                ndcg = self._ndcg_at_k(sample.expected_doc_ids, sample.retrieved_doc_ids, k)
                ndcg_sums[k] += ndcg
                sample_metrics[f"ndcg@{k}"] = ndcg

            # Faithfulness (simple token overlap)
            faith = self._faithfulness(sample.generated_answer, sample.context)
            faith_sum += faith
            sample_metrics["faithfulness"] = faith

            per_sample.append(sample_metrics)

        n = len(samples)
        return EvalMetrics(
            recall_at_k={k: v / n for k, v in recall_sums.items()},
            mrr=mrr_sum / n,
            ndcg_at_k={k: v / n for k, v in ndcg_sums.items()},
            faithfulness=faith_sum / n,
            num_samples=n,
            per_sample=per_sample,
        )

    @staticmethod
    def _recall_at_k(expected: list[str], retrieved: list[str], k: int) -> float:
        """Compute Recall@K.

        Args:
            expected: Ground-truth document IDs.
            retrieved: Retrieved document IDs in rank order.
            k: Cutoff.

        Returns:
            Recall score between 0 and 1.
        """
        if not expected:
            return 1.0
        retrieved_at_k = set(retrieved[:k])
        relevant_found = len(set(expected) & retrieved_at_k)
        return relevant_found / len(expected)

    @staticmethod
    def _mean_reciprocal_rank(expected: list[str], retrieved: list[str]) -> float:
        """Compute Mean Reciprocal Rank for a single query.

        Args:
            expected: Ground-truth document IDs.
            retrieved: Retrieved document IDs in rank order.

        Returns:
            Reciprocal rank (1/rank of first relevant result, or 0).
        """
        expected_set = set(expected)
        for i, doc_id in enumerate(retrieved):
            if doc_id in expected_set:
                return 1.0 / (i + 1)
        return 0.0

    @staticmethod
    def _ndcg_at_k(expected: list[str], retrieved: list[str], k: int) -> float:
        """Compute NDCG@K.

        Args:
            expected: Ground-truth document IDs.
            retrieved: Retrieved document IDs in rank order.
            k: Cutoff.

        Returns:
            NDCG score between 0 and 1.
        """
        expected_set = set(expected)

        # DCG
        dcg = 0.0
        for i, doc_id in enumerate(retrieved[:k]):
            rel = 1.0 if doc_id in expected_set else 0.0
            dcg += rel / math.log2(i + 2)  # i+2 because log2(1) = 0

        # Ideal DCG
        ideal_rels = sorted(
            [1.0 if doc_id in expected_set else 0.0 for doc_id in retrieved[:k]],
            reverse=True,
        )
        # Add missing relevant docs that could have been retrieved
        n_ideal = min(k, len(expected))
        ideal_rels_full = [1.0] * n_ideal + [0.0] * max(0, k - n_ideal)

        idcg = 0.0
        for i, rel in enumerate(ideal_rels_full[:k]):
            idcg += rel / math.log2(i + 2)

        return dcg / idcg if idcg > 0 else 0.0

    @staticmethod
    def _faithfulness(answer: str, context: str) -> float:
        """Estimate faithfulness using token overlap between answer and context.

        A simple heuristic: what fraction of substantive answer tokens appear in the context.

        Args:
            answer: Generated answer.
            context: Retrieved context.

        Returns:
            Faithfulness score between 0 and 1.
        """
        if not answer.strip() or not context.strip():
            return 1.0

        import re

        answer_tokens = set(re.findall(r"\w{4,}", answer.lower()))
        context_tokens = set(re.findall(r"\w{4,}", context.lower()))

        if not answer_tokens:
            return 1.0

        return len(answer_tokens & context_tokens) / len(answer_tokens)
