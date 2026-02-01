"""Tests for the embedding service."""

from __future__ import annotations

import pytest

from tests.conftest import MockEmbeddingService


class TestMockEmbeddingService:
    """Tests using the mock embedding service (no model loading required)."""

    def test_embed_text(self, mock_embedding_service: MockEmbeddingService) -> None:
        result = mock_embedding_service.embed_text("Hello world")
        assert isinstance(result, list)
        assert len(result) == mock_embedding_service.dimension
        assert all(isinstance(v, float) for v in result)

    def test_embed_text_deterministic(self, mock_embedding_service: MockEmbeddingService) -> None:
        r1 = mock_embedding_service.embed_text("same text")
        r2 = mock_embedding_service.embed_text("same text")
        assert r1 == r2

    def test_embed_text_different(self, mock_embedding_service: MockEmbeddingService) -> None:
        r1 = mock_embedding_service.embed_text("text one")
        r2 = mock_embedding_service.embed_text("text two")
        assert r1 != r2

    def test_embed_batch(self, mock_embedding_service: MockEmbeddingService) -> None:
        texts = ["first text", "second text", "third text"]
        result = mock_embedding_service.embed_batch(texts)
        assert len(result.embeddings) == 3
        assert result.computed_count == 3
        assert result.model_name == "mock"
        assert result.dimension == mock_embedding_service.dimension

    def test_embed_batch_empty(self, mock_embedding_service: MockEmbeddingService) -> None:
        result = mock_embedding_service.embed_batch([])
        assert len(result.embeddings) == 0

    def test_embed_batch_single(self, mock_embedding_service: MockEmbeddingService) -> None:
        result = mock_embedding_service.embed_batch(["single text"])
        assert len(result.embeddings) == 1
