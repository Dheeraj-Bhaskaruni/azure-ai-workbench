"""Text chunking strategies with a common base class."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from typing import Optional

import numpy as np

from src.ingestion.models import Chunk, ChunkMetadata


class BaseChunker(ABC):
    """Abstract base class for text chunking strategies."""

    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 64) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    @abstractmethod
    def chunk(self, text: str, document_id: str, source: str = "") -> list[Chunk]:
        """Split text into chunks.

        Args:
            text: The full text to split.
            document_id: Parent document ID.
            source: Source identifier for metadata.

        Returns:
            List of Chunk objects.
        """
        ...

    def _build_chunk(
        self,
        content: str,
        document_id: str,
        index: int,
        start_char: int,
        end_char: int,
        source: str = "",
        section_title: Optional[str] = None,
    ) -> Chunk:
        return Chunk(
            document_id=document_id,
            content=content,
            metadata=ChunkMetadata(
                source=source,
                chunk_index=index,
                start_char=start_char,
                end_char=end_char,
                section_title=section_title,
            ),
        )


class FixedSizeChunker(BaseChunker):
    """Split text into fixed character-length windows with overlap."""

    def chunk(self, text: str, document_id: str, source: str = "") -> list[Chunk]:
        chunks: list[Chunk] = []
        start = 0
        idx = 0
        while start < len(text):
            end = min(start + self.chunk_size, len(text))
            chunk_text = text[start:end]
            if chunk_text.strip():
                chunks.append(self._build_chunk(chunk_text, document_id, idx, start, end, source))
                idx += 1
            step = self.chunk_size - self.chunk_overlap
            start += max(step, 1)
        return chunks


class SentenceChunker(BaseChunker):
    """Split text on sentence boundaries, grouping sentences until chunk_size is reached."""

    SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")

    def chunk(self, text: str, document_id: str, source: str = "") -> list[Chunk]:
        if not text or not text.strip():
            return []
        sentences = self.SENTENCE_RE.split(text)
        chunks: list[Chunk] = []
        current_sentences: list[str] = []
        current_len = 0
        idx = 0
        char_offset = 0

        for sentence in sentences:
            sentence_len = len(sentence)
            if current_len + sentence_len > self.chunk_size and current_sentences:
                chunk_text = " ".join(current_sentences)
                start_char = char_offset
                end_char = start_char + len(chunk_text)
                chunks.append(self._build_chunk(chunk_text, document_id, idx, start_char, end_char, source))
                idx += 1
                # Keep overlap sentences
                overlap_sentences: list[str] = []
                overlap_len = 0
                for s in reversed(current_sentences):
                    if overlap_len + len(s) > self.chunk_overlap:
                        break
                    overlap_sentences.insert(0, s)
                    overlap_len += len(s) + 1
                char_offset = end_char - overlap_len if overlap_len else end_char
                current_sentences = overlap_sentences
                current_len = overlap_len

            current_sentences.append(sentence)
            current_len += sentence_len + 1

        if current_sentences:
            chunk_text = " ".join(current_sentences)
            start_char = char_offset
            end_char = start_char + len(chunk_text)
            chunks.append(self._build_chunk(chunk_text, document_id, idx, start_char, end_char, source))

        return chunks


class RecursiveChunker(BaseChunker):
    """Recursively split text using a hierarchy of separators."""

    DEFAULT_SEPARATORS: list[str] = ["\n\n", "\n", ". ", " ", ""]

    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 64,
        separators: Optional[list[str]] = None,
    ) -> None:
        super().__init__(chunk_size, chunk_overlap)
        self.separators = separators or self.DEFAULT_SEPARATORS

    def chunk(self, text: str, document_id: str, source: str = "") -> list[Chunk]:
        raw_chunks = self._recursive_split(text, self.separators)
        chunks: list[Chunk] = []
        char_offset = 0
        for idx, raw in enumerate(raw_chunks):
            start = text.find(raw, char_offset)
            if start == -1:
                start = char_offset
            end = start + len(raw)
            chunks.append(self._build_chunk(raw, document_id, idx, start, end, source))
            char_offset = max(char_offset, end - self.chunk_overlap)
        return chunks

    def _recursive_split(self, text: str, separators: list[str]) -> list[str]:
        if len(text) <= self.chunk_size:
            return [text] if text.strip() else []

        sep = separators[0] if separators else ""
        remaining_seps = separators[1:] if len(separators) > 1 else []

        if sep == "":
            # Character-level split as last resort
            results: list[str] = []
            start = 0
            while start < len(text):
                end = min(start + self.chunk_size, len(text))
                piece = text[start:end]
                if piece.strip():
                    results.append(piece)
                start += self.chunk_size - self.chunk_overlap
            return results

        parts = text.split(sep)
        merged: list[str] = []
        current: list[str] = []
        current_len = 0

        for part in parts:
            part_len = len(part) + len(sep)
            if current_len + part_len > self.chunk_size and current:
                merged_text = sep.join(current)
                if len(merged_text) > self.chunk_size and remaining_seps:
                    merged.extend(self._recursive_split(merged_text, remaining_seps))
                elif merged_text.strip():
                    merged.append(merged_text)
                # Keep overlap
                overlap_parts: list[str] = []
                overlap_len = 0
                for p in reversed(current):
                    if overlap_len + len(p) > self.chunk_overlap:
                        break
                    overlap_parts.insert(0, p)
                    overlap_len += len(p) + len(sep)
                current = overlap_parts
                current_len = overlap_len

            current.append(part)
            current_len += part_len

        if current:
            merged_text = sep.join(current)
            if len(merged_text) > self.chunk_size and remaining_seps:
                merged.extend(self._recursive_split(merged_text, remaining_seps))
            elif merged_text.strip():
                merged.append(merged_text)

        return merged


class SemanticChunker(BaseChunker):
    """Split text at points where embedding similarity drops significantly.

    Requires an embedding function that maps text to a vector.
    """

    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 64,
        embed_fn: Optional[object] = None,
        similarity_threshold: float = 0.5,
    ) -> None:
        super().__init__(chunk_size, chunk_overlap)
        self._embed_fn = embed_fn
        self.similarity_threshold = similarity_threshold

    def _cosine_similarity(self, a: list[float], b: list[float]) -> float:
        a_arr = np.array(a, dtype=np.float32)
        b_arr = np.array(b, dtype=np.float32)
        dot = float(np.dot(a_arr, b_arr))
        norm = float(np.linalg.norm(a_arr) * np.linalg.norm(b_arr))
        return dot / norm if norm > 0 else 0.0

    def chunk(self, text: str, document_id: str, source: str = "") -> list[Chunk]:
        # Split into sentences first
        sentences = re.split(r"(?<=[.!?])\s+", text)
        if not sentences:
            return []

        if self._embed_fn is None:
            # Fallback to recursive if no embedding function
            fallback = RecursiveChunker(self.chunk_size, self.chunk_overlap)
            return fallback.chunk(text, document_id, source)

        # Embed all sentences
        embeddings: list[list[float]] = []
        for sent in sentences:
            emb = self._embed_fn(sent)  # type: ignore[operator]
            embeddings.append(emb)

        # Find breakpoints where similarity drops below threshold
        breakpoints: list[int] = [0]
        for i in range(1, len(sentences)):
            sim = self._cosine_similarity(embeddings[i - 1], embeddings[i])
            if sim < self.similarity_threshold:
                breakpoints.append(i)
        breakpoints.append(len(sentences))

        chunks: list[Chunk] = []
        char_offset = 0
        for idx in range(len(breakpoints) - 1):
            start_sent = breakpoints[idx]
            end_sent = breakpoints[idx + 1]
            chunk_text = " ".join(sentences[start_sent:end_sent])
            if not chunk_text.strip():
                continue
            start_char = text.find(chunk_text[:50], char_offset)
            if start_char == -1:
                start_char = char_offset
            end_char = start_char + len(chunk_text)
            chunks.append(self._build_chunk(chunk_text, document_id, idx, start_char, end_char, source))
            char_offset = end_char

        return chunks


def get_chunker(strategy: str, chunk_size: int = 512, chunk_overlap: int = 64) -> BaseChunker:
    """Factory to create a chunker by strategy name.

    Args:
        strategy: One of 'fixed', 'sentence', 'recursive', 'semantic'.
        chunk_size: Maximum chunk size in characters.
        chunk_overlap: Overlap between consecutive chunks.

    Returns:
        A BaseChunker implementation.
    """
    chunkers: dict[str, type[BaseChunker]] = {
        "fixed": FixedSizeChunker,
        "sentence": SentenceChunker,
        "recursive": RecursiveChunker,
        "semantic": SemanticChunker,
    }
    cls = chunkers.get(strategy)
    if cls is None:
        raise ValueError(f"Unknown chunking strategy: {strategy}. Choose from {list(chunkers.keys())}")
    return cls(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
