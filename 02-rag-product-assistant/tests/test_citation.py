"""Tests for citation extraction and formatting."""

from __future__ import annotations

import pytest

from src.generation.citation import CitationExtractor, CitationResult, format_citations
from src.vectorstore.base import SearchResult


@pytest.fixture
def extractor() -> CitationExtractor:
    return CitationExtractor()


@pytest.fixture
def sources() -> list[SearchResult]:
    return [
        SearchResult(id="s1", content="Source one content about products.", score=0.9, metadata={"source": "doc1.pdf"}),
        SearchResult(id="s2", content="Source two content about features.", score=0.8, metadata={"source": "doc2.pdf"}),
        SearchResult(id="s3", content="Source three content about pricing.", score=0.7, metadata={"source": "doc3.pdf"}),
    ]


class TestCitationExtractor:
    def test_extract_single_citation(self, extractor: CitationExtractor, sources: list[SearchResult]) -> None:
        text = "The product has great features [1]."
        citations = extractor.extract(text, sources)
        assert len(citations) == 1
        assert citations[0].citation_id == 1
        assert citations[0].source_id == "s1"

    def test_extract_multiple_citations(self, extractor: CitationExtractor, sources: list[SearchResult]) -> None:
        text = "Features are described in [1] and pricing in [3]."
        citations = extractor.extract(text, sources)
        assert len(citations) == 2
        ids = {c.citation_id for c in citations}
        assert ids == {1, 3}

    def test_extract_duplicate_citations(self, extractor: CitationExtractor, sources: list[SearchResult]) -> None:
        text = "See [1] for details and also [1] again."
        citations = extractor.extract(text, sources)
        assert len(citations) == 1  # Deduplication

    def test_extract_no_citations(self, extractor: CitationExtractor, sources: list[SearchResult]) -> None:
        text = "No citations in this text."
        citations = extractor.extract(text, sources)
        assert len(citations) == 0

    def test_extract_invalid_citation_id(self, extractor: CitationExtractor, sources: list[SearchResult]) -> None:
        text = "Reference [99] is out of range."
        citations = extractor.extract(text, sources)
        assert len(citations) == 0

    def test_extract_all_ids(self, extractor: CitationExtractor) -> None:
        text = "See [3], [1], and [2]."
        ids = extractor.extract_all_ids(text)
        assert ids == [1, 2, 3]

    def test_validate_citations(self, extractor: CitationExtractor) -> None:
        text = "Valid [1] [2] and invalid [5]."
        valid, invalid = extractor.validate_citations(text, num_sources=3)
        assert valid == [1, 2]
        assert invalid == [5]

    def test_citation_text_span(self, extractor: CitationExtractor, sources: list[SearchResult]) -> None:
        text = "The product has excellent performance according to the documentation [1] which is very detailed."
        citations = extractor.extract(text, sources)
        assert len(citations) == 1
        assert "[1]" in citations[0].text_span


class TestFormatCitations:
    def test_format_empty(self) -> None:
        assert format_citations([]) == ""

    def test_format_with_citations(self, sources: list[SearchResult]) -> None:
        citations = [
            CitationResult(citation_id=1, source_id="s1", source_content="Source one content.", source_metadata={"source": "doc1.pdf"}, text_span="..."),
        ]
        result = format_citations(citations)
        assert "[1]" in result
        assert "doc1.pdf" in result
        assert "Sources" in result
