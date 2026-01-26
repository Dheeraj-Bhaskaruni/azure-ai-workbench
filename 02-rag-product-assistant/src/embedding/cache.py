"""Redis-backed embedding cache with TTL support."""

from __future__ import annotations

import hashlib
import json
from typing import Optional

import redis

from src.config.logging_config import get_logger

logger = get_logger(__name__)


class EmbeddingCache:
    """Caches embedding vectors in Redis to avoid redundant computation."""

    PREFIX = "emb_cache:"

    def __init__(self, redis_url: str = "redis://localhost:6379/0", ttl: int = 86400) -> None:
        """Initialize the cache.

        Args:
            redis_url: Redis connection URL.
            ttl: Time-to-live for cached entries in seconds.
        """
        self._client = redis.from_url(redis_url, decode_responses=True)
        self._ttl = ttl

    def _make_key(self, text: str, model_name: str) -> str:
        """Generate a deterministic cache key from text and model name."""
        content = f"{model_name}:{text}"
        digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
        return f"{self.PREFIX}{digest}"

    def get(self, text: str, model_name: str) -> Optional[list[float]]:
        """Retrieve a cached embedding.

        Args:
            text: The input text that was embedded.
            model_name: The model used for embedding.

        Returns:
            The embedding vector if cached, otherwise None.
        """
        key = self._make_key(text, model_name)
        try:
            raw = self._client.get(key)
            if raw is not None:
                return json.loads(raw)
        except redis.RedisError:
            logger.warning("cache_get_failed", key=key)
        return None

    def get_batch(self, texts: list[str], model_name: str) -> list[Optional[list[float]]]:
        """Retrieve multiple cached embeddings in a single round-trip.

        Args:
            texts: List of input texts.
            model_name: The model used for embedding.

        Returns:
            List of embeddings or None for cache misses.
        """
        keys = [self._make_key(t, model_name) for t in texts]
        try:
            raw_values = self._client.mget(keys)
            results: list[Optional[list[float]]] = []
            for raw in raw_values:
                if raw is not None:
                    results.append(json.loads(raw))
                else:
                    results.append(None)
            return results
        except redis.RedisError:
            logger.warning("cache_get_batch_failed")
            return [None] * len(texts)

    def set(self, text: str, model_name: str, embedding: list[float]) -> None:
        """Store an embedding in the cache.

        Args:
            text: The input text.
            model_name: The model used.
            embedding: The embedding vector.
        """
        key = self._make_key(text, model_name)
        try:
            self._client.setex(key, self._ttl, json.dumps(embedding))
        except redis.RedisError:
            logger.warning("cache_set_failed", key=key)

    def set_batch(self, texts: list[str], model_name: str, embeddings: list[list[float]]) -> None:
        """Store multiple embeddings in the cache.

        Args:
            texts: List of input texts.
            model_name: The model used.
            embeddings: Corresponding embedding vectors.
        """
        try:
            pipe = self._client.pipeline()
            for text, emb in zip(texts, embeddings):
                key = self._make_key(text, model_name)
                pipe.setex(key, self._ttl, json.dumps(emb))
            pipe.execute()
        except redis.RedisError:
            logger.warning("cache_set_batch_failed")

    def clear(self) -> int:
        """Remove all cached embeddings.

        Returns:
            Number of keys deleted.
        """
        try:
            keys = list(self._client.scan_iter(match=f"{self.PREFIX}*"))
            if keys:
                return int(self._client.delete(*keys))
        except redis.RedisError:
            logger.warning("cache_clear_failed")
        return 0

    def ping(self) -> bool:
        """Check connectivity to Redis."""
        try:
            return self._client.ping()
        except redis.RedisError:
            return False
