"""Cross-encoder reranking for improved retrieval precision."""

from __future__ import annotations

from typing import Optional

from sentence_transformers import CrossEncoder

from src.config.logging_config import get_logger
from src.vectorstore.base import SearchResult

logger = get_logger(__name__)


class CrossEncoderReranker:
    """Reranks retrieval results using a cross-encoder model."""

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        device: str = "cpu",
        top_k: Optional[int] = None,
    ) -> None:
        """Initialize the cross-encoder reranker.

        Args:
            model_name: HuggingFace model name for cross-encoding.
            device: Device for inference (cpu/cuda).
            top_k: If set, return only top_k results after reranking.
        """
        self._model = CrossEncoder(model_name, device=device)
        self._top_k = top_k
        logger.info("reranker_initialized", model=model_name, device=device)

    def rerank(
        self,
        query: str,
        results: list[SearchResult],
        top_k: Optional[int] = None,
    ) -> list[SearchResult]:
        """Rerank search results using cross-encoder scores.

        Args:
            query: The user query.
            results: Candidate search results from initial retrieval.
            top_k: Override the default top_k for this call.

        Returns:
            Reranked list of SearchResult, highest score first.
        """
        if not results:
            return []

        k = top_k or self._top_k or len(results)
        pairs = [(query, r.content) for r in results]

        scores = self._model.predict(pairs)

        scored_results: list[tuple[float, SearchResult]] = []
        for score, result in zip(scores, results):
            reranked = SearchResult(
                id=result.id,
                content=result.content,
                score=float(score),
                metadata={**result.metadata, "original_score": result.score},
            )
            scored_results.append((float(score), reranked))

        scored_results.sort(key=lambda x: x[0], reverse=True)

        final = [r for _, r in scored_results[:k]]
        logger.info("reranking_complete", input_count=len(results), output_count=len(final))
        return final
