"""Tests for the cross-encoder reranker (using mocked model)."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from src.vectorstore.base import SearchResult


class TestCrossEncoderReranker:
    """Test reranker logic with mocked cross-encoder model."""

    @pytest.fixture
    def mock_reranker(self) -> MagicMock:
        """Create a reranker with a mocked cross-encoder."""
        with patch("src.retrieval.reranker.CrossEncoder") as MockCE:
            instance = MockCE.return_value
            # Return descending scores to reverse the input order
            instance.predict.return_value = np.array([0.3, 0.9, 0.7])

            from src.retrieval.reranker import CrossEncoderReranker

            reranker = CrossEncoderReranker.__new__(CrossEncoderReranker)
            reranker._model = instance
            reranker._top_k = None
            return reranker

    def test_rerank_reorders(self, mock_reranker: MagicMock, sample_search_results: list[SearchResult]) -> None:
        results = mock_reranker.rerank("test query", sample_search_results)
        assert len(results) == 3
        # Highest score should be first
        assert results[0].score == pytest.approx(0.9)
        assert results[1].score == pytest.approx(0.7)
        assert results[2].score == pytest.approx(0.3)

    def test_rerank_with_top_k(self, mock_reranker: MagicMock, sample_search_results: list[SearchResult]) -> None:
        results = mock_reranker.rerank("test query", sample_search_results, top_k=2)
        assert len(results) == 2
        assert results[0].score == pytest.approx(0.9)

    def test_rerank_empty(self, mock_reranker: MagicMock) -> None:
        results = mock_reranker.rerank("test query", [])
        assert len(results) == 0

    def test_rerank_preserves_metadata(self, mock_reranker: MagicMock, sample_search_results: list[SearchResult]) -> None:
        results = mock_reranker.rerank("test query", sample_search_results)
        for result in results:
            assert "original_score" in result.metadata
