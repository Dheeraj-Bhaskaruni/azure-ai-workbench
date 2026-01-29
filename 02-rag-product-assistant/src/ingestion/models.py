"""Pydantic models for document ingestion."""

from __future__ import annotations

import uuid
from datetime import datetime
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field


class DocumentType(str, Enum):
    PDF = "pdf"
    DOCX = "docx"
    HTML = "html"
    MARKDOWN = "markdown"
    TEXT = "text"


class DocumentMetadata(BaseModel):
    """Metadata attached to an ingested document."""

    source: str = ""
    title: Optional[str] = None
    author: Optional[str] = None
    created_at: Optional[datetime] = None
    page_count: Optional[int] = None
    document_type: Optional[DocumentType] = None
    language: Optional[str] = None
    tags: list[str] = Field(default_factory=list)
    custom: dict[str, Any] = Field(default_factory=dict)


class Document(BaseModel):
    """Represents a full ingested document before chunking."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    content: str
    metadata: DocumentMetadata = Field(default_factory=DocumentMetadata)
    sections: list[DocumentSection] = Field(default_factory=list)


class DocumentSection(BaseModel):
    """A detected section within a document."""

    title: str
    content: str
    level: int = 1
    page_number: Optional[int] = None


class Chunk(BaseModel):
    """A chunk of text derived from a document."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    document_id: str
    content: str
    metadata: ChunkMetadata = Field(default_factory=lambda: ChunkMetadata())
    embedding: Optional[list[float]] = None


class ChunkMetadata(BaseModel):
    """Metadata specific to a chunk."""

    source: str = ""
    page_number: Optional[int] = None
    section_title: Optional[str] = None
    chunk_index: int = 0
    start_char: int = 0
    end_char: int = 0
    token_count: Optional[int] = None


# Allow forward references
Document.model_rebuild()
