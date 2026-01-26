"""Abstract base class for vector store implementations."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class SearchResult:
    """A single result from a vector similarity search."""

    id: str
    content: str
    score: float
    metadata: dict[str, Any] = field(default_factory=dict)


class VectorStore(ABC):
    """Abstract interface for vector storage backends."""

    @abstractmethod
    def create_collection(self, name: str, dimension: int, **kwargs: Any) -> None:
        """Create a new collection / index.

        Args:
            name: Collection name.
            dimension: Embedding dimension.
        """
        ...

    @abstractmethod
    def delete_collection(self, name: str) -> None:
        """Delete an existing collection.

        Args:
            name: Collection name.
        """
        ...

    @abstractmethod
    def list_collections(self) -> list[str]:
        """List all available collection names."""
        ...

    @abstractmethod
    def add(
        self,
        collection: str,
        ids: list[str],
        embeddings: list[list[float]],
        documents: list[str],
        metadatas: Optional[list[dict[str, Any]]] = None,
    ) -> None:
        """Add vectors with associated documents to a collection.

        Args:
            collection: Target collection name.
            ids: Unique identifiers for each vector.
            embeddings: Embedding vectors.
            documents: Raw text documents.
            metadatas: Optional metadata dicts for each vector.
        """
        ...

    @abstractmethod
    def search(
        self,
        collection: str,
        query_embedding: list[float],
        top_k: int = 10,
        filter_metadata: Optional[dict[str, Any]] = None,
    ) -> list[SearchResult]:
        """Search for the most similar vectors.

        Args:
            collection: Collection to search.
            query_embedding: Query vector.
            top_k: Number of results to return.
            filter_metadata: Optional metadata filter.

        Returns:
            List of SearchResult ordered by similarity (highest first).
        """
        ...

    @abstractmethod
    def delete(self, collection: str, ids: list[str]) -> None:
        """Delete vectors by their IDs.

        Args:
            collection: Collection name.
            ids: IDs of vectors to remove.
        """
        ...

    @abstractmethod
    def update(
        self,
        collection: str,
        ids: list[str],
        embeddings: Optional[list[list[float]]] = None,
        documents: Optional[list[str]] = None,
        metadatas: Optional[list[dict[str, Any]]] = None,
    ) -> None:
        """Update existing vectors in a collection.

        Args:
            collection: Collection name.
            ids: IDs of vectors to update.
            embeddings: New embedding vectors (optional).
            documents: New documents (optional).
            metadatas: New metadata dicts (optional).
        """
        ...

    @abstractmethod
    def count(self, collection: str) -> int:
        """Return the number of vectors in a collection."""
        ...
