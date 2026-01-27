"""Hybrid retrieval combining BM25 sparse search with dense vector search."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from typing import Any, Optional

from src.config.logging_config import get_logger
from src.embedding.embedder import EmbeddingService
from src.vectorstore.base import SearchResult, VectorStore

logger = get_logger(__name__)


class BM25:
    """In-memory BM25 scoring over a corpus of documents."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._corpus: list[tuple[str, list[str]]] = []  # (doc_id, tokens)
        self._doc_lengths: list[int] = []
        self._avg_dl: float = 0.0
        self._df: Counter[str] = Counter()
        self._n: int = 0

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return re.findall(r"\w+", text.lower())

    def index(self, documents: list[tuple[str, str]]) -> None:
        """Index a list of (id, text) pairs.

        Args:
            documents: List of (document_id, text) tuples.
        """
        self._corpus = []
        self._df = Counter()

        for doc_id, text in documents:
            tokens = self._tokenize(text)
            self._corpus.append((doc_id, tokens))
            self._doc_lengths.append(len(tokens))
            unique_tokens = set(tokens)
            for token in unique_tokens:
                self._df[token] += 1

        self._n = len(self._corpus)
        self._avg_dl = sum(self._doc_lengths) / max(self._n, 1)

    def search(self, query: str, top_k: int = 10) -> list[tuple[str, float]]:
        """Score all documents against the query.

        Args:
            query: Search query text.
            top_k: Number of top results.

        Returns:
            List of (doc_id, score) tuples sorted by descending score.
        """
        query_tokens = self._tokenize(query)
        scores: list[tuple[str, float]] = []

        for i, (doc_id, doc_tokens) in enumerate(self._corpus):
            score = 0.0
            tf_counter = Counter(doc_tokens)
            dl = self._doc_lengths[i]

            for qt in query_tokens:
                if qt not in self._df:
                    continue
                tf = tf_counter.get(qt, 0)
                df = self._df[qt]
                idf = math.log((self._n - df + 0.5) / (df + 0.5) + 1.0)
                numerator = tf * (self.k1 + 1)
                denominator = tf + self.k1 * (1 - self.b + self.b * dl / self._avg_dl)
                score += idf * numerator / denominator

            scores.append((doc_id, score))

        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]


class HybridRetriever:
    """Combines BM25 sparse retrieval with dense vector retrieval using Reciprocal Rank Fusion."""

    def __init__(
        self,
        vector_store: VectorStore,
        embedding_service: EmbeddingService,
        collection: str = "products",
        top_k: int = 10,
        alpha: float = 0.5,
        rrf_k: int = 60,
    ) -> None:
        """Initialize hybrid retriever.

        Args:
            vector_store: Dense vector store.
            embedding_service: Embedding service for queries.
            collection: Collection name.
            top_k: Number of final results.
            alpha: Weight for dense scores (1-alpha for BM25).
            rrf_k: RRF constant (higher = less emphasis on rank).
        """
        self.vector_store = vector_store
        self.embedding_service = embedding_service
        self.collection = collection
        self.top_k = top_k
        self.alpha = alpha
        self.rrf_k = rrf_k
        self._bm25 = BM25()
        self._doc_map: dict[str, str] = {}  # id -> content
        self._meta_map: dict[str, dict[str, Any]] = {}

    def index_documents(self, documents: list[tuple[str, str, dict[str, Any]]]) -> None:
        """Build the BM25 index from documents.

        Args:
            documents: List of (id, text, metadata) tuples.
        """
        bm25_docs: list[tuple[str, str]] = []
        for doc_id, text, meta in documents:
            bm25_docs.append((doc_id, text))
            self._doc_map[doc_id] = text
            self._meta_map[doc_id] = meta
        self._bm25.index(bm25_docs)
        logger.info("bm25_indexed", count=len(documents))

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        filter_metadata: Optional[dict[str, Any]] = None,
    ) -> list[SearchResult]:
        """Perform hybrid retrieval with reciprocal rank fusion.

        Args:
            query: User query.
            top_k: Override default top_k.
            filter_metadata: Optional metadata filter for dense search.

        Returns:
            Fused and ranked list of SearchResult.
        """
        k = top_k or self.top_k
        fetch_k = k * 3

        # Dense retrieval
        query_embedding = self.embedding_service.embed_text(query)
        dense_results = self.vector_store.search(
            collection=self.collection,
            query_embedding=query_embedding,
            top_k=fetch_k,
            filter_metadata=filter_metadata,
        )

        # Sparse retrieval
        sparse_results = self._bm25.search(query, top_k=fetch_k)

        # Reciprocal Rank Fusion
        fused_scores: defaultdict[str, float] = defaultdict(float)

        for rank, result in enumerate(dense_results):
            fused_scores[result.id] += self.alpha * (1.0 / (self.rrf_k + rank + 1))

        for rank, (doc_id, _score) in enumerate(sparse_results):
            fused_scores[doc_id] += (1 - self.alpha) * (1.0 / (self.rrf_k + rank + 1))

        # Build results
        all_results: dict[str, SearchResult] = {}
        for r in dense_results:
            all_results[r.id] = r

        for doc_id, _score in sparse_results:
            if doc_id not in all_results:
                content = self._doc_map.get(doc_id, "")
                meta = self._meta_map.get(doc_id, {})
                all_results[doc_id] = SearchResult(id=doc_id, content=content, score=0.0, metadata=meta)

        ranked: list[SearchResult] = []
        for doc_id, fused_score in sorted(fused_scores.items(), key=lambda x: x[1], reverse=True):
            if doc_id in all_results:
                result = all_results[doc_id]
                ranked.append(
                    SearchResult(
                        id=result.id,
                        content=result.content,
                        score=fused_score,
                        metadata=result.metadata,
                    )
                )

        logger.info(
            "hybrid_retrieval_complete",
            dense_count=len(dense_results),
            sparse_count=len(sparse_results),
            fused_count=len(ranked),
        )
        return ranked[:k]
