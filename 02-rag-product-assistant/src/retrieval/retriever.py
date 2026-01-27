"""Core retriever with vector similarity search and MMR reranking."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from src.config.logging_config import get_logger
from src.embedding.embedder import EmbeddingService
from src.vectorstore.base import SearchResult, VectorStore

logger = get_logger(__name__)


class Retriever:
    """Retrieves relevant documents from a vector store with optional MMR diversity reranking."""

    def __init__(
        self,
        vector_store: VectorStore,
        embedding_service: EmbeddingService,
        collection: str = "products",
        top_k: int = 10,
        mmr_lambda: float = 0.7,
    ) -> None:
        """Initialize the retriever.

        Args:
            vector_store: Vector store backend.
            embedding_service: Service to embed queries.
            collection: Name of the collection to search.
            top_k: Number of results to retrieve.
            mmr_lambda: Trade-off between relevance and diversity (1.0 = pure relevance).
        """
        self.vector_store = vector_store
        self.embedding_service = embedding_service
        self.collection = collection
        self.top_k = top_k
        self.mmr_lambda = mmr_lambda

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        filter_metadata: Optional[dict[str, Any]] = None,
        use_mmr: bool = False,
    ) -> list[SearchResult]:
        """Retrieve relevant documents for a query.

        Args:
            query: User query text.
            top_k: Override default top_k.
            filter_metadata: Optional metadata filters.
            use_mmr: If True, apply MMR reranking for diversity.

        Returns:
            Ranked list of SearchResult.
        """
        k = top_k or self.top_k
        query_embedding = self.embedding_service.embed_text(query)

        # Fetch more candidates if using MMR
        fetch_k = k * 3 if use_mmr else k
        results = self.vector_store.search(
            collection=self.collection,
            query_embedding=query_embedding,
            top_k=fetch_k,
            filter_metadata=filter_metadata,
        )

        if use_mmr and len(results) > k:
            results = self._mmr_rerank(query_embedding, results, k)

        logger.info("retrieval_complete", query_len=len(query), results=len(results))
        return results[:k]

    def _mmr_rerank(
        self,
        query_embedding: list[float],
        candidates: list[SearchResult],
        k: int,
    ) -> list[SearchResult]:
        """Apply Maximal Marginal Relevance reranking.

        Balances relevance to the query against diversity among selected results.

        Args:
            query_embedding: The query vector.
            candidates: Initial candidate results.
            k: Number of results to select.

        Returns:
            Reranked list of SearchResult.
        """
        if not candidates:
            return []

        query_vec = np.array(query_embedding, dtype=np.float32)

        # Re-embed candidates from their content to get their vectors
        candidate_embeddings: list[np.ndarray] = []
        for c in candidates:
            vec = np.array(self.embedding_service.embed_text(c.content), dtype=np.float32)
            candidate_embeddings.append(vec)

        selected_indices: list[int] = []
        remaining_indices = list(range(len(candidates)))

        for _ in range(min(k, len(candidates))):
            best_idx = -1
            best_score = -float("inf")

            for idx in remaining_indices:
                # Relevance to query
                relevance = float(np.dot(query_vec, candidate_embeddings[idx]) / (
                    np.linalg.norm(query_vec) * np.linalg.norm(candidate_embeddings[idx]) + 1e-10
                ))

                # Max similarity to already selected
                max_sim = 0.0
                for sel_idx in selected_indices:
                    sim = float(np.dot(candidate_embeddings[idx], candidate_embeddings[sel_idx]) / (
                        np.linalg.norm(candidate_embeddings[idx]) * np.linalg.norm(candidate_embeddings[sel_idx]) + 1e-10
                    ))
                    max_sim = max(max_sim, sim)

                mmr_score = self.mmr_lambda * relevance - (1 - self.mmr_lambda) * max_sim
                if mmr_score > best_score:
                    best_score = mmr_score
                    best_idx = idx

            if best_idx >= 0:
                selected_indices.append(best_idx)
                remaining_indices.remove(best_idx)

        return [candidates[i] for i in selected_indices]
