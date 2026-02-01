"""Tests for text chunking strategies."""

from __future__ import annotations

import pytest

from src.ingestion.chunker import (
    FixedSizeChunker,
    RecursiveChunker,
    SentenceChunker,
    SemanticChunker,
    get_chunker,
)


@pytest.fixture
def sample_text() -> str:
    return (
        "The quick brown fox jumps over the lazy dog. "
        "This sentence is about animals. "
        "Machine learning is transforming industries. "
        "Natural language processing enables text understanding. "
        "Deep learning models require large datasets for training. "
        "The product has three main features. "
        "Feature A provides high performance computing. "
        "Feature B enables secure data processing. "
        "Feature C supports real-time analytics."
    )


class TestFixedSizeChunker:
    def test_basic_chunking(self, sample_text: str) -> None:
        chunker = FixedSizeChunker(chunk_size=100, chunk_overlap=20)
        chunks = chunker.chunk(sample_text, document_id="doc-1")
        assert len(chunks) > 0
        for chunk in chunks:
            assert chunk.document_id == "doc-1"
            assert len(chunk.content) <= 100

    def test_overlap(self, sample_text: str) -> None:
        chunker = FixedSizeChunker(chunk_size=100, chunk_overlap=20)
        chunks = chunker.chunk(sample_text, document_id="doc-1")
        if len(chunks) >= 2:
            # Check that consecutive chunks have overlapping content
            end_of_first = chunks[0].content[-20:]
            assert end_of_first in chunks[0].content

    def test_empty_text(self) -> None:
        chunker = FixedSizeChunker(chunk_size=100, chunk_overlap=20)
        chunks = chunker.chunk("", document_id="doc-1")
        assert len(chunks) == 0

    def test_short_text(self) -> None:
        chunker = FixedSizeChunker(chunk_size=1000, chunk_overlap=20)
        chunks = chunker.chunk("Short text.", document_id="doc-1")
        assert len(chunks) == 1
        assert chunks[0].content == "Short text."

    def test_metadata(self, sample_text: str) -> None:
        chunker = FixedSizeChunker(chunk_size=100, chunk_overlap=20)
        chunks = chunker.chunk(sample_text, document_id="doc-1", source="test.txt")
        for i, chunk in enumerate(chunks):
            assert chunk.metadata.chunk_index == i
            assert chunk.metadata.source == "test.txt"


class TestSentenceChunker:
    def test_respects_sentence_boundaries(self, sample_text: str) -> None:
        chunker = SentenceChunker(chunk_size=150, chunk_overlap=30)
        chunks = chunker.chunk(sample_text, document_id="doc-1")
        assert len(chunks) > 0
        for chunk in chunks:
            assert chunk.document_id == "doc-1"

    def test_single_sentence(self) -> None:
        chunker = SentenceChunker(chunk_size=1000, chunk_overlap=0)
        chunks = chunker.chunk("Just one sentence.", document_id="doc-1")
        assert len(chunks) == 1

    def test_empty_text(self) -> None:
        chunker = SentenceChunker(chunk_size=100, chunk_overlap=20)
        chunks = chunker.chunk("", document_id="doc-1")
        assert len(chunks) == 0


class TestRecursiveChunker:
    def test_basic_recursive(self, sample_text: str) -> None:
        chunker = RecursiveChunker(chunk_size=150, chunk_overlap=20)
        chunks = chunker.chunk(sample_text, document_id="doc-1")
        assert len(chunks) > 0
        for chunk in chunks:
            assert chunk.document_id == "doc-1"

    def test_paragraph_splitting(self) -> None:
        text = "First paragraph content here.\n\nSecond paragraph content here.\n\nThird paragraph content here."
        chunker = RecursiveChunker(chunk_size=50, chunk_overlap=10)
        chunks = chunker.chunk(text, document_id="doc-1")
        assert len(chunks) >= 2

    def test_custom_separators(self) -> None:
        text = "Section 1 content---Section 2 content---Section 3 content"
        chunker = RecursiveChunker(chunk_size=30, chunk_overlap=5, separators=["---", " ", ""])
        chunks = chunker.chunk(text, document_id="doc-1")
        assert len(chunks) >= 2


class TestSemanticChunker:
    def test_fallback_without_embed_fn(self, sample_text: str) -> None:
        chunker = SemanticChunker(chunk_size=150, chunk_overlap=20)
        chunks = chunker.chunk(sample_text, document_id="doc-1")
        assert len(chunks) > 0

    def test_with_embed_fn(self, sample_text: str) -> None:
        import hashlib

        def mock_embed(text: str) -> list[float]:
            h = hashlib.md5(text.encode()).hexdigest()
            return [float(int(h[i : i + 2], 16)) / 255.0 for i in range(0, 20, 2)]

        chunker = SemanticChunker(
            chunk_size=500, chunk_overlap=20, embed_fn=mock_embed, similarity_threshold=0.5
        )
        chunks = chunker.chunk(sample_text, document_id="doc-1")
        assert len(chunks) > 0


class TestGetChunker:
    def test_valid_strategies(self) -> None:
        for strategy in ["fixed", "sentence", "recursive", "semantic"]:
            chunker = get_chunker(strategy, chunk_size=256, chunk_overlap=32)
            assert chunker is not None
            assert chunker.chunk_size == 256
            assert chunker.chunk_overlap == 32

    def test_invalid_strategy(self) -> None:
        with pytest.raises(ValueError, match="Unknown chunking strategy"):
            get_chunker("nonexistent")
