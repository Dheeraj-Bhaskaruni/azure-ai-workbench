"""Shared test fixtures for the RAG Product Assistant."""

from __future__ import annotations

from typing import Any, Iterator, Optional
from unittest.mock import MagicMock

import pytest

from src.embedding.models import EmbeddingConfig
from src.generation.llm_client import BaseLLMClient
from src.generation.prompt_manager import PromptManager, PromptTemplate
from src.ingestion.models import Chunk, ChunkMetadata, Document, DocumentMetadata
from src.vectorstore.base import SearchResult, VectorStore


# ── Mock Vector Store ────────────────────────────────────────────────────────


class MockVectorStore(VectorStore):
    """In-memory vector store for testing."""

    def __init__(self) -> None:
        self._collections: dict[str, dict[str, dict[str, Any]]] = {}

    def create_collection(self, name: str, dimension: int, **kwargs: Any) -> None:
        if name not in self._collections:
            self._collections[name] = {}

    def delete_collection(self, name: str) -> None:
        self._collections.pop(name, None)

    def list_collections(self) -> list[str]:
        return list(self._collections.keys())

    def add(
        self,
        collection: str,
        ids: list[str],
        embeddings: list[list[float]],
        documents: list[str],
        metadatas: Optional[list[dict[str, Any]]] = None,
    ) -> None:
        col = self._collections.setdefault(collection, {})
        for i, uid in enumerate(ids):
            col[uid] = {
                "embedding": embeddings[i],
                "document": documents[i],
                "metadata": metadatas[i] if metadatas else {},
            }

    def search(
        self,
        collection: str,
        query_embedding: list[float],
        top_k: int = 10,
        filter_metadata: Optional[dict[str, Any]] = None,
    ) -> list[SearchResult]:
        col = self._collections.get(collection, {})
        results = []
        for uid, data in list(col.items())[:top_k]:
            results.append(
                SearchResult(
                    id=uid,
                    content=data["document"],
                    score=0.9,
                    metadata=data["metadata"],
                )
            )
        return results

    def delete(self, collection: str, ids: list[str]) -> None:
        col = self._collections.get(collection, {})
        for uid in ids:
            col.pop(uid, None)

    def update(
        self,
        collection: str,
        ids: list[str],
        embeddings: Optional[list[list[float]]] = None,
        documents: Optional[list[str]] = None,
        metadatas: Optional[list[dict[str, Any]]] = None,
    ) -> None:
        col = self._collections.get(collection, {})
        for i, uid in enumerate(ids):
            if uid in col:
                if embeddings:
                    col[uid]["embedding"] = embeddings[i]
                if documents:
                    col[uid]["document"] = documents[i]
                if metadatas:
                    col[uid]["metadata"] = metadatas[i]

    def count(self, collection: str) -> int:
        return len(self._collections.get(collection, {}))


# ── Mock LLM Client ─────────────────────────────────────────────────────────


class MockLLMClient(BaseLLMClient):
    """Mock LLM client for testing."""

    def __init__(self, response: str = "This is a test answer based on [1] the context.") -> None:
        self._response = response

    def generate(self, prompt: str, **kwargs: Any) -> str:
        return self._response

    def generate_stream(self, prompt: str, **kwargs: Any) -> Iterator[str]:
        for word in self._response.split():
            yield word + " "

    async def agenerate(self, prompt: str, **kwargs: Any) -> str:
        return self._response

    async def agenerate_stream(self, prompt: str, **kwargs: Any):  # type: ignore[override]
        for word in self._response.split():
            yield word + " "


# ── Mock Embedding Service ───────────────────────────────────────────────────


class MockEmbeddingService:
    """Mock embedding service for testing."""

    def __init__(self, dimension: int = 384) -> None:
        self.dimension = dimension
        self.config = EmbeddingConfig(dimension=dimension)

    def embed_text(self, text: str) -> list[float]:
        import hashlib

        h = hashlib.md5(text.encode()).hexdigest()
        return [float(int(h[i : i + 2], 16)) / 255.0 for i in range(0, min(len(h), self.dimension * 2), 2)] + [0.0] * max(
            0, self.dimension - 16
        )

    def embed_batch(self, texts: list[str], show_progress: bool = False):  # type: ignore[no-untyped-def]
        from src.embedding.models import EmbeddingResult

        embeddings = [self.embed_text(t) for t in texts]
        return EmbeddingResult(
            embeddings=embeddings,
            model_name="mock",
            dimension=self.dimension,
            cached_count=0,
            computed_count=len(texts),
        )


# ── Fixtures ─────────────────────────────────────────────────────────────────


@pytest.fixture
def mock_vector_store() -> MockVectorStore:
    store = MockVectorStore()
    store.create_collection("products", 384)
    return store


@pytest.fixture
def mock_embedding_service() -> MockEmbeddingService:
    return MockEmbeddingService(dimension=384)


@pytest.fixture
def mock_llm_client() -> MockLLMClient:
    return MockLLMClient()


@pytest.fixture
def sample_document() -> Document:
    return Document(
        id="doc-1",
        content="This is a test product document. It has multiple sentences. The product has features A, B, and C.",
        metadata=DocumentMetadata(source="test.txt", title="Test Product"),
    )


@pytest.fixture
def sample_chunks() -> list[Chunk]:
    return [
        Chunk(
            id="chunk-1",
            document_id="doc-1",
            content="This is a test product document.",
            metadata=ChunkMetadata(source="test.txt", chunk_index=0, start_char=0, end_char=32),
        ),
        Chunk(
            id="chunk-2",
            document_id="doc-1",
            content="It has multiple sentences.",
            metadata=ChunkMetadata(source="test.txt", chunk_index=1, start_char=33, end_char=58),
        ),
        Chunk(
            id="chunk-3",
            document_id="doc-1",
            content="The product has features A, B, and C.",
            metadata=ChunkMetadata(source="test.txt", chunk_index=2, start_char=59, end_char=95),
        ),
    ]


@pytest.fixture
def sample_search_results() -> list[SearchResult]:
    return [
        SearchResult(
            id="chunk-1",
            content="The product supports feature A with high performance.",
            score=0.95,
            metadata={"source": "product_doc.pdf"},
        ),
        SearchResult(
            id="chunk-2",
            content="Feature B provides enhanced security capabilities.",
            score=0.88,
            metadata={"source": "product_doc.pdf"},
        ),
        SearchResult(
            id="chunk-3",
            content="Feature C enables real-time monitoring and alerting.",
            score=0.82,
            metadata={"source": "admin_guide.pdf"},
        ),
    ]


@pytest.fixture
def prompt_manager(tmp_path: Any) -> PromptManager:
    """Create a PromptManager with a test QA template."""
    qa_yaml = tmp_path / "qa.yaml"
    qa_yaml.write_text(
        """name: qa
version: "1.0"
description: Test QA template
variables:
  - query
  - context
system_prompt: |
  You are a helpful assistant. Answer based on the context. Cite sources using [n] notation.
user_prompt: |
  Context:
  {{ context }}

  Question: {{ query }}
"""
    )
    return PromptManager(str(tmp_path))
