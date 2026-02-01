"""Tests for the retriever."""

from __future__ import annotations

import pytest

from src.retrieval.retriever import Retriever
from src.vectorstore.base import SearchResult
from tests.conftest import MockEmbeddingService, MockVectorStore


@pytest.fixture
def populated_store(mock_vector_store: MockVectorStore, mock_embedding_service: MockEmbeddingService) -> MockVectorStore:
    """A vector store with some test data."""
    texts = [
        "Product A has high performance features.",
        "Product B provides security capabilities.",
        "Product C supports real-time analytics.",
        "The admin guide covers configuration settings.",
        "Installation requires Python 3.11 or higher.",
    ]
    ids = [f"chunk-{i}" for i in range(len(texts))]
    embeddings = [mock_embedding_service.embed_text(t) for t in texts]
    metadatas = [{"source": f"doc-{i}.pdf", "chunk_index": i} for i in range(len(texts))]

    mock_vector_store.add(
        collection="products",
        ids=ids,
        embeddings=embeddings,
        documents=texts,
        metadatas=metadatas,
    )
    return mock_vector_store


@pytest.fixture
def retriever(populated_store: MockVectorStore, mock_embedding_service: MockEmbeddingService) -> Retriever:
    return Retriever(
        vector_store=populated_store,
        embedding_service=mock_embedding_service,  # type: ignore[arg-type]
        collection="products",
        top_k=3,
    )


class TestRetriever:
    def test_basic_retrieval(self, retriever: Retriever) -> None:
        results = retriever.retrieve("What features does the product have?")
        assert len(results) <= 3
        assert all(isinstance(r, SearchResult) for r in results)

    def test_top_k_override(self, retriever: Retriever) -> None:
        results = retriever.retrieve("features", top_k=2)
        assert len(results) <= 2

    def test_results_have_content(self, retriever: Retriever) -> None:
        results = retriever.retrieve("performance")
        for r in results:
            assert r.content
            assert r.id
            assert isinstance(r.score, float)

    def test_empty_collection(self, mock_embedding_service: MockEmbeddingService) -> None:
        empty_store = MockVectorStore()
        empty_store.create_collection("empty", 384)
        retriever = Retriever(
            vector_store=empty_store,
            embedding_service=mock_embedding_service,  # type: ignore[arg-type]
            collection="empty",
        )
        results = retriever.retrieve("anything")
        assert len(results) == 0

    def test_mmr_retrieval(self, retriever: Retriever) -> None:
        results = retriever.retrieve("product features", use_mmr=True, top_k=3)
        assert len(results) <= 3
