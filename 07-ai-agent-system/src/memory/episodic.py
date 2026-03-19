"""Episodic memory — persists task outcomes and strategies in Cosmos DB."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Optional

from src.config.logging_config import get_logger
from src.config.settings import get_settings
from src.memory.base import MemoryEntry, MemoryInterface

logger = get_logger(__name__)


class EpisodicMemory(MemoryInterface):
    """Long-term episodic memory backed by Azure Cosmos DB.

    Each entry corresponds to a completed task or notable event.
    Falls back gracefully to an in-memory dict when Cosmos DB is not configured.
    """

    def __init__(self, cosmos_client: Optional[Any] = None) -> None:
        self._client = cosmos_client
        self._fallback: dict[str, MemoryEntry] = {}
        self._use_fallback = cosmos_client is None

    def _ensure_client(self) -> None:
        if self._client is None and not self._use_fallback:
            try:
                from src.azure_integration.cosmos_client import get_cosmos_client

                self._client = get_cosmos_client()
                self._use_fallback = False
            except Exception:
                self._use_fallback = True

    def _container(self) -> Any:
        settings = get_settings()
        db = self._client.get_database_client(settings.cosmos_database)
        return db.get_container_client(settings.cosmos_episodic_container)

    # ── MemoryInterface ───────────────────────────────────────────────────
    async def store(self, entry: MemoryEntry) -> str:
        self._ensure_client()
        if self._use_fallback:
            self._fallback[entry.id] = entry
            return entry.id

        doc = {
            "id": entry.id,
            "content": entry.content,
            "metadata": entry.metadata,
            "source": entry.source,
            "memory_type": "episodic",
            "created_at": entry.created_at.isoformat(),
        }
        try:
            self._container().upsert_item(doc)
            logger.debug("episodic_stored", id=entry.id)
        except Exception as exc:
            logger.warning("episodic_store_failed", error=str(exc))
            self._fallback[entry.id] = entry
        return entry.id

    async def retrieve(self, entry_id: str) -> Optional[MemoryEntry]:
        self._ensure_client()
        if self._use_fallback:
            return self._fallback.get(entry_id)
        try:
            doc = self._container().read_item(item=entry_id, partition_key=entry_id)
            return MemoryEntry(
                id=doc["id"],
                content=doc["content"],
                metadata=doc.get("metadata", {}),
                source=doc.get("source"),
                memory_type="episodic",
                created_at=datetime.fromisoformat(doc["created_at"]),
            )
        except Exception:
            return self._fallback.get(entry_id)

    async def search(
        self,
        query: str,
        top_k: int = 5,
        filters: Optional[dict[str, Any]] = None,
    ) -> list[MemoryEntry]:
        self._ensure_client()
        if self._use_fallback:
            q = query.lower()
            results = [e for e in self._fallback.values() if q in e.content.lower()]
            return results[:top_k]

        # Simple keyword search using CONTAINS; replace with vector search in production
        sql = f"SELECT TOP {top_k} * FROM c WHERE CONTAINS(LOWER(c.content), '{query.lower()}')"
        try:
            items = list(
                self._container().query_items(query=sql, enable_cross_partition_query=True)
            )
            return [
                MemoryEntry(
                    id=d["id"],
                    content=d["content"],
                    metadata=d.get("metadata", {}),
                    source=d.get("source"),
                    memory_type="episodic",
                    created_at=datetime.fromisoformat(d["created_at"]),
                )
                for d in items
            ]
        except Exception as exc:
            logger.warning("episodic_search_failed", error=str(exc))
            return []

    async def delete(self, entry_id: str) -> bool:
        self._ensure_client()
        self._fallback.pop(entry_id, None)
        if self._use_fallback:
            return True
        try:
            self._container().delete_item(item=entry_id, partition_key=entry_id)
            return True
        except Exception:
            return False

    async def clear(self) -> None:
        self._fallback.clear()
