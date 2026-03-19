"""Semantic memory — embedding-based vector retrieval backed by Cosmos DB."""

from __future__ import annotations

import math
from typing import Any, Optional

from src.config.logging_config import get_logger
from src.memory.base import MemoryEntry, MemoryInterface

logger = get_logger(__name__)


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two vectors."""
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


class SemanticMemory(MemoryInterface):
    """Long-term knowledge store with embedding-based nearest-neighbour retrieval.

    When Cosmos DB vector search is not configured, falls back to an in-memory
    flat cosine search over stored embeddings. Embeddings are generated via the
    Azure OpenAI embedding deployment specified in settings.
    """

    def __init__(
        self,
        cosmos_client: Optional[Any] = None,
        openai_client: Optional[Any] = None,
    ) -> None:
        self._cosmos_client = cosmos_client
        self._openai_client = openai_client
        self._fallback: dict[str, MemoryEntry] = {}
        self._use_fallback = cosmos_client is None

    # ── Embedding helper ─────────────────────────────────────────────────
    async def _embed(self, text: str) -> Optional[list[float]]:
        """Generate an embedding for the given text."""
        try:
            if self._openai_client is None:
                from src.azure_integration.openai_client import get_openai_client

                self._openai_client = get_openai_client()
            from src.config.settings import get_settings

            settings = get_settings()
            response = await self._openai_client.embeddings.create(
                model=settings.azure_openai_embedding_deployment,
                input=text,
            )
            return response.data[0].embedding
        except Exception as exc:
            logger.warning("embedding_failed", error=str(exc))
            return None

    def _container(self) -> Any:
        from src.config.settings import get_settings

        settings = get_settings()
        db = self._cosmos_client.get_database_client(settings.cosmos_database)
        return db.get_container_client(settings.cosmos_semantic_container)

    # ── MemoryInterface ───────────────────────────────────────────────────
    async def store(self, entry: MemoryEntry) -> str:
        if entry.embedding is None:
            entry.embedding = await self._embed(entry.content)

        if self._use_fallback:
            self._fallback[entry.id] = entry
            return entry.id

        doc: dict[str, Any] = {
            "id": entry.id,
            "content": entry.content,
            "metadata": entry.metadata,
            "source": entry.source,
            "memory_type": "semantic",
            "embedding": entry.embedding,
            "created_at": entry.created_at.isoformat(),
        }
        try:
            self._container().upsert_item(doc)
        except Exception as exc:
            logger.warning("semantic_store_failed", error=str(exc))
            self._fallback[entry.id] = entry
        return entry.id

    async def retrieve(self, entry_id: str) -> Optional[MemoryEntry]:
        if self._use_fallback:
            return self._fallback.get(entry_id)
        try:
            doc = self._container().read_item(item=entry_id, partition_key=entry_id)
            return MemoryEntry(**doc)
        except Exception:
            return self._fallback.get(entry_id)

    async def search(
        self,
        query: str,
        top_k: int = 5,
        filters: Optional[dict[str, Any]] = None,
    ) -> list[MemoryEntry]:
        """Vector similarity search — falls back to in-memory cosine when offline."""
        query_vec = await self._embed(query)

        if self._use_fallback or query_vec is None:
            # Flat cosine search over in-memory fallback
            scored: list[tuple[float, MemoryEntry]] = []
            for entry in self._fallback.values():
                if entry.embedding:
                    score = _cosine_similarity(query_vec or [], entry.embedding)
                else:
                    score = 0.0
                scored.append((score, entry))
            scored.sort(key=lambda x: x[0], reverse=True)
            return [e for _, e in scored[:top_k]]

        # Cosmos DB vector search (requires vector index configured on container)
        try:
            vq = str(query_vec)  # Cosmos VectorDistance function expects array literal
            sql = (
                f"SELECT TOP {top_k} c.id, c.content, c.metadata, c.source, "
                f"c.created_at, VectorDistance(c.embedding, {vq}) AS score "
                f"FROM c ORDER BY VectorDistance(c.embedding, {vq})"
            )
            items = list(
                self._container().query_items(query=sql, enable_cross_partition_query=True)
            )
            return [
                MemoryEntry(
                    id=d["id"],
                    content=d["content"],
                    metadata=d.get("metadata", {}),
                    source=d.get("source"),
                    memory_type="semantic",
                )
                for d in items
            ]
        except Exception as exc:
            logger.warning("semantic_search_failed", error=str(exc))
            return []

    async def delete(self, entry_id: str) -> bool:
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
