"""Working memory — in-process, token-bounded conversation context."""

from __future__ import annotations

from collections import deque
from typing import Any, Optional

from src.config.settings import get_settings
from src.memory.base import MemoryEntry, MemoryInterface


class WorkingMemory(MemoryInterface):
    """Short-term in-memory store for a single agent's active context.

    Entries are kept in a deque; oldest entries are automatically evicted
    when the cumulative character count exceeds ``max_tokens * 4`` (a rough
    chars-per-token approximation).
    """

    def __init__(self, max_tokens: Optional[int] = None) -> None:
        settings = get_settings()
        self._max_chars = (max_tokens or settings.working_memory_max_tokens) * 4
        self._entries: deque[MemoryEntry] = deque()
        self._index: dict[str, MemoryEntry] = {}

    # ── MemoryInterface implementation ───────────────────────────────────
    async def store(self, entry: MemoryEntry) -> str:
        self._entries.append(entry)
        self._index[entry.id] = entry
        self._evict()
        return entry.id

    async def retrieve(self, entry_id: str) -> Optional[MemoryEntry]:
        return self._index.get(entry_id)

    async def search(
        self,
        query: str,
        top_k: int = 5,
        filters: Optional[dict[str, Any]] = None,
    ) -> list[MemoryEntry]:
        """Simple case-insensitive substring search over entry content."""
        query_lower = query.lower()
        results = [
            e
            for e in self._entries
            if query_lower in e.content.lower()
        ]
        if filters:
            for key, value in filters.items():
                results = [e for e in results if e.metadata.get(key) == value]
        return results[:top_k]

    async def delete(self, entry_id: str) -> bool:
        entry = self._index.pop(entry_id, None)
        if entry is None:
            return False
        try:
            self._entries.remove(entry)
        except ValueError:
            pass
        return True

    async def clear(self) -> None:
        self._entries.clear()
        self._index.clear()

    # ── Additional helpers ────────────────────────────────────────────────
    def to_messages(self) -> list[dict[str, str]]:
        """Return entries as an OpenAI messages list for chat context injection."""
        messages = []
        for entry in self._entries:
            role = entry.metadata.get("role", "user")
            messages.append({"role": role, "content": entry.content})
        return messages

    def all_entries(self) -> list[MemoryEntry]:
        return list(self._entries)

    def __len__(self) -> int:
        return len(self._entries)

    # ── Private ───────────────────────────────────────────────────────────
    def _evict(self) -> None:
        """Remove oldest entries until total character count is within budget."""
        total = sum(len(e.content) for e in self._entries)
        while total > self._max_chars and self._entries:
            evicted = self._entries.popleft()
            self._index.pop(evicted.id, None)
            total -= len(evicted.content)
