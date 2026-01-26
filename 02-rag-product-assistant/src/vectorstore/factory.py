"""Factory for creating vector store instances."""

from __future__ import annotations

from src.config.settings import Settings, VectorStoreBackend
from src.vectorstore.base import VectorStore
from src.vectorstore.chromadb_store import ChromaDBStore
from src.vectorstore.weaviate_store import WeaviateStore


def create_vector_store(settings: Settings) -> VectorStore:
    """Create and return a vector store instance based on application settings.

    Args:
        settings: Application settings.

    Returns:
        A VectorStore implementation.

    Raises:
        ValueError: If the backend is not supported.
    """
    backend = settings.vector_store_backend

    if backend == VectorStoreBackend.CHROMADB:
        return ChromaDBStore(
            host=settings.chromadb_host,
            port=settings.chromadb_port,
        )
    elif backend == VectorStoreBackend.WEAVIATE:
        api_key = settings.weaviate_api_key.get_secret_value() if settings.weaviate_api_key else None
        return WeaviateStore(
            url=settings.weaviate_url,
            api_key=api_key,
        )
    else:
        raise ValueError(f"Unsupported vector store backend: {backend}")
