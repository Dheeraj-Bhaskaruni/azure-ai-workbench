"""Memory interface and shared data models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime, timezone
from typing import Any, Optional
from uuid import uuid4

from pydantic import BaseModel, Field


class MemoryEntry(BaseModel):
    """A single unit stored in any memory tier."""

    id: str = Field(default_factory=lambda: str(uuid4()))
    content: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    # For semantic memory: embedding vector
    embedding: Optional[list[float]] = None
    # Tag the source (agent name, task id, etc.)
    source: Optional[str] = None
    memory_type: str = "general"  # episodic | semantic | working


class MemoryInterface(ABC):
    """Abstract interface all memory backends must implement."""

    @abstractmethod
    async def store(self, entry: MemoryEntry) -> str:
        """Persist a memory entry; return its id."""

    @abstractmethod
    async def retrieve(self, entry_id: str) -> Optional[MemoryEntry]:
        """Fetch a single entry by id."""

    @abstractmethod
    async def search(
        self,
        query: str,
        top_k: int = 5,
        filters: Optional[dict[str, Any]] = None,
    ) -> list[MemoryEntry]:
        """Search entries by keyword or vector similarity."""

    @abstractmethod
    async def delete(self, entry_id: str) -> bool:
        """Remove an entry; returns True if deleted."""

    @abstractmethod
    async def clear(self) -> None:
        """Delete all entries (use with care)."""
