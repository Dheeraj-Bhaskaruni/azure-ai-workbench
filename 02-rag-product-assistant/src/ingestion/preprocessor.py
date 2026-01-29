"""Document preprocessing utilities: table extraction, metadata, section detection."""

from __future__ import annotations

import re
from typing import Any, Optional

from src.ingestion.models import DocumentSection


def extract_tables(text: str) -> list[list[list[str]]]:
    """Extract simple pipe-delimited Markdown tables from text.

    Returns a list of tables, each table a list of rows, each row a list of cells.
    """
    tables: list[list[list[str]]] = []
    lines = text.split("\n")
    current_table: list[list[str]] = []
    in_table = False

    for line in lines:
        stripped = line.strip()
        if "|" in stripped and stripped.startswith("|"):
            cells = [c.strip() for c in stripped.strip("|").split("|")]
            # Skip separator rows like |---|---|
            if all(re.fullmatch(r"-+:?|:?-+:?", c) for c in cells):
                continue
            current_table.append(cells)
            in_table = True
        else:
            if in_table and current_table:
                tables.append(current_table)
                current_table = []
            in_table = False

    if current_table:
        tables.append(current_table)

    return tables


def extract_metadata(text: str) -> dict[str, Any]:
    """Extract inline metadata from a document's text.

    Looks for YAML front matter (between --- delimiters) and key: value patterns.
    """
    metadata: dict[str, Any] = {}

    # Try YAML front matter
    fm_match = re.match(r"^---\s*\n(.*?)\n---\s*\n", text, re.DOTALL)
    if fm_match:
        for line in fm_match.group(1).split("\n"):
            if ":" in line:
                key, _, value = line.partition(":")
                key = key.strip().lower()
                value = value.strip().strip("\"'")
                if value:
                    metadata[key] = value

    # Extract common patterns
    date_match = re.search(r"\b(date|published|created)\s*[:]\s*(.+)", text, re.IGNORECASE)
    if date_match:
        metadata.setdefault("date", date_match.group(2).strip())

    author_match = re.search(r"\b(author|by)\s*[:]\s*(.+)", text, re.IGNORECASE)
    if author_match:
        metadata.setdefault("author", author_match.group(2).strip())

    return metadata


def detect_sections(text: str) -> list[DocumentSection]:
    """Detect hierarchical sections from Markdown-style headings or numbered headings.

    Returns a list of DocumentSection with title, content, and heading level.
    """
    heading_re = re.compile(r"^(#{1,6})\s+(.+)$", re.MULTILINE)
    numbered_re = re.compile(r"^(\d+(?:\.\d+)*)\s+(.+)$", re.MULTILINE)

    headings: list[tuple[int, str, int]] = []

    for match in heading_re.finditer(text):
        level = len(match.group(1))
        title = match.group(2).strip()
        headings.append((match.start(), title, level))

    if not headings:
        # Try numbered headings
        for match in numbered_re.finditer(text):
            level = match.group(1).count(".") + 1
            title = match.group(2).strip()
            headings.append((match.start(), title, level))

    if not headings:
        return []

    sections: list[DocumentSection] = []
    for i, (start, title, level) in enumerate(headings):
        end = headings[i + 1][0] if i + 1 < len(headings) else len(text)
        # Content starts after the heading line
        line_end = text.find("\n", start)
        content_start = line_end + 1 if line_end != -1 else end
        content = text[content_start:end].strip()
        sections.append(DocumentSection(title=title, content=content, level=level))

    return sections


def remove_headers_footers(
    text: str,
    header_patterns: Optional[list[str]] = None,
    footer_patterns: Optional[list[str]] = None,
    max_header_lines: int = 3,
    max_footer_lines: int = 3,
) -> str:
    """Remove repetitive headers and footers from multi-page documents.

    Args:
        text: Full document text (pages separated by form-feed or double newline).
        header_patterns: Regex patterns to match header lines.
        footer_patterns: Regex patterns to match footer lines.
        max_header_lines: Maximum number of lines from the top of each page to check.
        max_footer_lines: Maximum number of lines from the bottom of each page to check.

    Returns:
        Cleaned text with headers and footers removed.
    """
    default_header_patterns = [
        r"^\s*page\s+\d+\s*(of\s+\d+)?\s*$",
        r"^\s*confidential\s*$",
        r"^\s*draft\s*$",
    ]
    default_footer_patterns = [
        r"^\s*page\s+\d+\s*(of\s+\d+)?\s*$",
        r"^\s*\d+\s*$",
        r"^\s*copyright\s.*$",
    ]

    header_pats = [re.compile(p, re.IGNORECASE) for p in (header_patterns or default_header_patterns)]
    footer_pats = [re.compile(p, re.IGNORECASE) for p in (footer_patterns or default_footer_patterns)]

    # Split into pages by form-feed character
    pages = text.split("\f") if "\f" in text else [text]

    cleaned_pages: list[str] = []
    for page in pages:
        lines = page.split("\n")

        # Remove header lines
        start = 0
        for i in range(min(max_header_lines, len(lines))):
            if any(pat.match(lines[i]) for pat in header_pats):
                start = i + 1

        # Remove footer lines
        end = len(lines)
        for i in range(len(lines) - 1, max(len(lines) - max_footer_lines - 1, start - 1), -1):
            if any(pat.match(lines[i]) for pat in footer_pats):
                end = i

        cleaned_pages.append("\n".join(lines[start:end]))

    return "\n\n".join(cleaned_pages)
