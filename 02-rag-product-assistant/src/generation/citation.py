"""Citation extraction and source mapping from LLM responses."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

from src.vectorstore.base import SearchResult


@dataclass
class CitationResult:
    """A citation reference extracted from generated text."""

    citation_id: int
    source_id: str
    source_content: str
    source_metadata: dict[str, object]
    text_span: str


class CitationExtractor:
    """Extracts [1]-style citations from text and maps them to source documents."""

    CITATION_PATTERN = re.compile(r"\[(\d+)\]")

    def extract(self, text: str, sources: list[SearchResult]) -> list[CitationResult]:
        """Extract citations from generated text and map to sources.

        Args:
            text: LLM-generated text containing [n] citations.
            sources: Retrieved source documents, indexed starting at 1.

        Returns:
            List of CitationResult objects for each valid citation found.
        """
        matches = self.CITATION_PATTERN.finditer(text)
        citations: list[CitationResult] = []
        seen: set[int] = set()

        for match in matches:
            cid = int(match.group(1))
            if cid in seen:
                continue
            seen.add(cid)

            source_idx = cid - 1  # citations are 1-indexed
            if 0 <= source_idx < len(sources):
                source = sources[source_idx]
                span = self._extract_surrounding_text(text, match.start(), match.end())
                citations.append(
                    CitationResult(
                        citation_id=cid,
                        source_id=source.id,
                        source_content=source.content,
                        source_metadata=source.metadata,
                        text_span=span,
                    )
                )

        return citations

    def extract_all_ids(self, text: str) -> list[int]:
        """Extract all unique citation IDs from text.

        Args:
            text: Text containing [n] citations.

        Returns:
            Sorted list of unique citation IDs.
        """
        return sorted({int(m.group(1)) for m in self.CITATION_PATTERN.finditer(text)})

    def validate_citations(self, text: str, num_sources: int) -> tuple[list[int], list[int]]:
        """Validate that all citations refer to valid source indices.

        Args:
            text: Generated text.
            num_sources: Total number of available sources.

        Returns:
            Tuple of (valid_ids, invalid_ids).
        """
        all_ids = self.extract_all_ids(text)
        valid = [cid for cid in all_ids if 1 <= cid <= num_sources]
        invalid = [cid for cid in all_ids if cid < 1 or cid > num_sources]
        return valid, invalid

    @staticmethod
    def _extract_surrounding_text(text: str, start: int, end: int, window: int = 100) -> str:
        """Extract text surrounding a citation reference.

        Args:
            text: Full text.
            start: Start position of the citation.
            end: End position of the citation.
            window: Character window size.

        Returns:
            Substring around the citation.
        """
        ctx_start = max(0, start - window)
        ctx_end = min(len(text), end + window)
        span = text[ctx_start:ctx_end].strip()
        if ctx_start > 0:
            span = "..." + span
        if ctx_end < len(text):
            span = span + "..."
        return span


def format_citations(citations: list[CitationResult]) -> str:
    """Format citations as a numbered reference list.

    Args:
        citations: Extracted citations.

    Returns:
        Formatted reference string.
    """
    if not citations:
        return ""
    lines: list[str] = ["\n--- Sources ---"]
    for c in citations:
        source = c.source_metadata.get("source", "unknown")
        preview = c.source_content[:150].replace("\n", " ")
        lines.append(f"[{c.citation_id}] {source}: {preview}...")
    return "\n".join(lines)
