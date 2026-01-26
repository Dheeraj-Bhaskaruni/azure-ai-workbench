"""Weaviate vector store implementation."""

from __future__ import annotations

from typing import Any, Optional

import weaviate
from weaviate.classes.config import Configure, DataType, Property
from weaviate.classes.query import Filter, MetadataQuery

from src.config.logging_config import get_logger
from src.vectorstore.base import SearchResult, VectorStore

logger = get_logger(__name__)


class WeaviateStore(VectorStore):
    """Vector store backed by Weaviate."""

    def __init__(self, url: str = "http://localhost:8080", api_key: Optional[str] = None) -> None:
        """Initialize Weaviate client.

        Args:
            url: Weaviate server URL.
            api_key: Optional API key for authentication.
        """
        auth = weaviate.auth.AuthApiKey(api_key=api_key) if api_key else None
        self._client = weaviate.connect_to_custom(
            http_host=url.replace("http://", "").replace("https://", "").split(":")[0],
            http_port=int(url.split(":")[-1]) if ":" in url.rsplit("/", 1)[-1] else 8080,
            http_secure=url.startswith("https"),
            grpc_host=url.replace("http://", "").replace("https://", "").split(":")[0],
            grpc_port=50051,
            grpc_secure=url.startswith("https"),
            auth_credentials=auth,
        )
        logger.info("weaviate_connected", url=url)

    def create_collection(self, name: str, dimension: int, **kwargs: Any) -> None:
        if not self._client.collections.exists(name):
            self._client.collections.create(
                name=name,
                vectorizer_config=Configure.Vectorizer.none(),
                properties=[
                    Property(name="content", data_type=DataType.TEXT),
                    Property(name="doc_id", data_type=DataType.TEXT),
                    Property(name="source", data_type=DataType.TEXT),
                    Property(name="chunk_index", data_type=DataType.INT),
                ],
            )
            logger.info("weaviate_collection_created", name=name, dimension=dimension)

    def delete_collection(self, name: str) -> None:
        self._client.collections.delete(name)
        logger.info("weaviate_collection_deleted", name=name)

    def list_collections(self) -> list[str]:
        response = self._client.collections.list_all()
        return list(response.keys())

    def add(
        self,
        collection: str,
        ids: list[str],
        embeddings: list[list[float]],
        documents: list[str],
        metadatas: Optional[list[dict[str, Any]]] = None,
    ) -> None:
        col = self._client.collections.get(collection)
        with col.batch.dynamic() as batch:
            for i, (uid, emb, doc) in enumerate(zip(ids, embeddings, documents)):
                properties: dict[str, Any] = {"content": doc}
                if metadatas and i < len(metadatas):
                    for k, v in metadatas[i].items():
                        if isinstance(v, (str, int, float, bool)):
                            properties[k] = v
                batch.add_object(
                    properties=properties,
                    vector=emb,
                    uuid=uid,
                )
        logger.info("weaviate_vectors_added", collection=collection, count=len(ids))

    def search(
        self,
        collection: str,
        query_embedding: list[float],
        top_k: int = 10,
        filter_metadata: Optional[dict[str, Any]] = None,
    ) -> list[SearchResult]:
        col = self._client.collections.get(collection)

        query_kwargs: dict[str, Any] = {
            "near_vector": query_embedding,
            "limit": top_k,
            "return_metadata": MetadataQuery(distance=True),
        }

        if filter_metadata:
            filters = None
            for key, value in filter_metadata.items():
                f = Filter.by_property(key).equal(value)
                filters = f if filters is None else filters & f
            query_kwargs["filters"] = filters

        response = col.query.near_vector(**query_kwargs)

        results: list[SearchResult] = []
        for obj in response.objects:
            distance = obj.metadata.distance if obj.metadata.distance is not None else 0.0
            score = 1.0 - distance
            content = obj.properties.get("content", "")
            meta = {k: v for k, v in obj.properties.items() if k != "content"}
            results.append(
                SearchResult(
                    id=str(obj.uuid),
                    content=content,
                    score=score,
                    metadata=meta,
                )
            )
        return results

    def delete(self, collection: str, ids: list[str]) -> None:
        col = self._client.collections.get(collection)
        for uid in ids:
            col.data.delete_by_id(uid)
        logger.info("weaviate_vectors_deleted", collection=collection, count=len(ids))

    def update(
        self,
        collection: str,
        ids: list[str],
        embeddings: Optional[list[list[float]]] = None,
        documents: Optional[list[str]] = None,
        metadatas: Optional[list[dict[str, Any]]] = None,
    ) -> None:
        col = self._client.collections.get(collection)
        for i, uid in enumerate(ids):
            properties: dict[str, Any] = {}
            if documents and i < len(documents):
                properties["content"] = documents[i]
            if metadatas and i < len(metadatas):
                for k, v in metadatas[i].items():
                    if isinstance(v, (str, int, float, bool)):
                        properties[k] = v
            vector = embeddings[i] if embeddings and i < len(embeddings) else None
            col.data.update(uuid=uid, properties=properties if properties else None, vector=vector)
        logger.info("weaviate_vectors_updated", collection=collection, count=len(ids))

    def count(self, collection: str) -> int:
        col = self._client.collections.get(collection)
        response = col.aggregate.over_all(total_count=True)
        return response.total_count or 0

    def close(self) -> None:
        """Close the Weaviate client connection."""
        self._client.close()
