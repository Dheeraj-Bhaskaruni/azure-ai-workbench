"""ChromaDB vector store implementation."""

from __future__ import annotations

from typing import Any, Optional

import chromadb
from chromadb.config import Settings as ChromaSettings

from src.config.logging_config import get_logger
from src.vectorstore.base import SearchResult, VectorStore

logger = get_logger(__name__)


class ChromaDBStore(VectorStore):
    """Vector store backed by ChromaDB."""

    def __init__(self, host: str = "localhost", port: int = 8000) -> None:
        """Initialize ChromaDB client.

        Args:
            host: ChromaDB server host.
            port: ChromaDB server port.
        """
        self._client = chromadb.HttpClient(
            host=host,
            port=port,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        logger.info("chromadb_connected", host=host, port=port)

    def create_collection(self, name: str, dimension: int, **kwargs: Any) -> None:
        distance_fn = kwargs.get("distance_fn", "cosine")
        self._client.get_or_create_collection(
            name=name,
            metadata={"hnsw:space": distance_fn, "dimension": dimension},
        )
        logger.info("collection_created", name=name, dimension=dimension)

    def delete_collection(self, name: str) -> None:
        self._client.delete_collection(name=name)
        logger.info("collection_deleted", name=name)

    def list_collections(self) -> list[str]:
        collections = self._client.list_collections()
        return [c.name for c in collections]

    def add(
        self,
        collection: str,
        ids: list[str],
        embeddings: list[list[float]],
        documents: list[str],
        metadatas: Optional[list[dict[str, Any]]] = None,
    ) -> None:
        col = self._client.get_collection(collection)
        add_kwargs: dict[str, Any] = {
            "ids": ids,
            "embeddings": embeddings,
            "documents": documents,
        }
        if metadatas is not None:
            # ChromaDB requires metadata values to be str, int, float, or bool
            sanitized = [self._sanitize_metadata(m) for m in metadatas]
            add_kwargs["metadatas"] = sanitized
        col.add(**add_kwargs)
        logger.info("vectors_added", collection=collection, count=len(ids))

    def search(
        self,
        collection: str,
        query_embedding: list[float],
        top_k: int = 10,
        filter_metadata: Optional[dict[str, Any]] = None,
    ) -> list[SearchResult]:
        col = self._client.get_collection(collection)
        query_kwargs: dict[str, Any] = {
            "query_embeddings": [query_embedding],
            "n_results": top_k,
            "include": ["documents", "metadatas", "distances"],
        }
        if filter_metadata:
            query_kwargs["where"] = filter_metadata

        results = col.query(**query_kwargs)

        search_results: list[SearchResult] = []
        if results["ids"] and results["ids"][0]:
            ids = results["ids"][0]
            documents = results["documents"][0] if results["documents"] else [""] * len(ids)
            distances = results["distances"][0] if results["distances"] else [0.0] * len(ids)
            metadatas = results["metadatas"][0] if results["metadatas"] else [{}] * len(ids)

            for id_, doc, dist, meta in zip(ids, documents, distances, metadatas):
                # ChromaDB returns distances; convert to similarity score
                score = 1.0 - dist if dist <= 1.0 else 1.0 / (1.0 + dist)
                search_results.append(
                    SearchResult(id=id_, content=doc or "", score=score, metadata=meta or {})
                )

        return search_results

    def delete(self, collection: str, ids: list[str]) -> None:
        col = self._client.get_collection(collection)
        col.delete(ids=ids)
        logger.info("vectors_deleted", collection=collection, count=len(ids))

    def update(
        self,
        collection: str,
        ids: list[str],
        embeddings: Optional[list[list[float]]] = None,
        documents: Optional[list[str]] = None,
        metadatas: Optional[list[dict[str, Any]]] = None,
    ) -> None:
        col = self._client.get_collection(collection)
        update_kwargs: dict[str, Any] = {"ids": ids}
        if embeddings is not None:
            update_kwargs["embeddings"] = embeddings
        if documents is not None:
            update_kwargs["documents"] = documents
        if metadatas is not None:
            update_kwargs["metadatas"] = [self._sanitize_metadata(m) for m in metadatas]
        col.update(**update_kwargs)
        logger.info("vectors_updated", collection=collection, count=len(ids))

    def count(self, collection: str) -> int:
        col = self._client.get_collection(collection)
        return col.count()

    @staticmethod
    def _sanitize_metadata(meta: dict[str, Any]) -> dict[str, Any]:
        """Ensure metadata values are ChromaDB-compatible types."""
        sanitized: dict[str, Any] = {}
        for k, v in meta.items():
            if isinstance(v, (str, int, float, bool)):
                sanitized[k] = v
            elif v is None:
                continue
            else:
                sanitized[k] = str(v)
        return sanitized
