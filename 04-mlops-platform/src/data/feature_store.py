"""
Simple feature store with local and Redis backends.
"""
from __future__ import annotations

import json
import time
import uuid
from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any, Optional

from pydantic import BaseModel, Field

from src.config.logging_config import get_logger

logger = get_logger(__name__)


class FeatureDefinition(BaseModel):
    """Definition of a feature."""
    name: str
    dtype: str = "float64"
    description: str = ""
    source: str = ""
    tags: dict[str, str] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=datetime.utcnow)


class FeatureGroup(BaseModel):
    """A group of related features."""
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    name: str
    entity_key: str = "entity_id"  # Primary key column
    features: list[FeatureDefinition] = Field(default_factory=list)
    description: str = ""
    tags: dict[str, str] = Field(default_factory=dict)
    ttl_seconds: int = 0  # 0 = no expiry
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)


class FeatureBackend(ABC):
    """Abstract backend for feature storage."""

    @abstractmethod
    def set(self, group: str, entity_id: str, features: dict[str, Any], ttl: int = 0) -> None:
        ...

    @abstractmethod
    def get(self, group: str, entity_id: str, feature_names: list[str] | None = None) -> dict[str, Any]:
        ...

    @abstractmethod
    def delete(self, group: str, entity_id: str) -> bool:
        ...

    @abstractmethod
    def list_entities(self, group: str) -> list[str]:
        ...


class LocalFeatureBackend(FeatureBackend):
    """In-memory feature backend for development."""

    def __init__(self) -> None:
        self._store: dict[str, dict[str, dict[str, Any]]] = {}  # group -> entity_id -> features
        self._expiry: dict[str, dict[str, float]] = {}  # group -> entity_id -> expiry_timestamp

    def set(self, group: str, entity_id: str, features: dict[str, Any], ttl: int = 0) -> None:
        if group not in self._store:
            self._store[group] = {}
            self._expiry[group] = {}
        self._store[group][entity_id] = features
        if ttl > 0:
            self._expiry[group][entity_id] = time.time() + ttl

    def get(self, group: str, entity_id: str, feature_names: list[str] | None = None) -> dict[str, Any]:
        if group not in self._store or entity_id not in self._store[group]:
            return {}

        # Check expiry
        exp = self._expiry.get(group, {}).get(entity_id, 0)
        if exp > 0 and time.time() > exp:
            del self._store[group][entity_id]
            del self._expiry[group][entity_id]
            return {}

        features = self._store[group][entity_id]
        if feature_names:
            return {k: v for k, v in features.items() if k in feature_names}
        return dict(features)

    def delete(self, group: str, entity_id: str) -> bool:
        if group in self._store and entity_id in self._store[group]:
            del self._store[group][entity_id]
            self._expiry.get(group, {}).pop(entity_id, None)
            return True
        return False

    def list_entities(self, group: str) -> list[str]:
        return list(self._store.get(group, {}).keys())


class RedisFeatureBackend(FeatureBackend):
    """Redis-backed feature store for production."""

    def __init__(self, redis_url: str = "redis://localhost:6379/0"):
        try:
            import redis
        except ImportError:
            raise ImportError("redis is required: pip install redis")
        self._client = redis.from_url(redis_url, decode_responses=True)
        logger.info("Redis feature backend initialized", url=redis_url)

    def _key(self, group: str, entity_id: str) -> str:
        return f"feature:{group}:{entity_id}"

    def set(self, group: str, entity_id: str, features: dict[str, Any], ttl: int = 0) -> None:
        key = self._key(group, entity_id)
        self._client.hset(key, mapping={k: json.dumps(v) for k, v in features.items()})
        if ttl > 0:
            self._client.expire(key, ttl)
        # Track entity in group set
        self._client.sadd(f"feature_group:{group}", entity_id)

    def get(self, group: str, entity_id: str, feature_names: list[str] | None = None) -> dict[str, Any]:
        key = self._key(group, entity_id)
        if feature_names:
            values = self._client.hmget(key, feature_names)
            return {
                name: json.loads(val) if val else None
                for name, val in zip(feature_names, values)
                if val is not None
            }
        raw = self._client.hgetall(key)
        return {k: json.loads(v) for k, v in raw.items()}

    def delete(self, group: str, entity_id: str) -> bool:
        key = self._key(group, entity_id)
        deleted = self._client.delete(key)
        self._client.srem(f"feature_group:{group}", entity_id)
        return deleted > 0

    def list_entities(self, group: str) -> list[str]:
        return list(self._client.smembers(f"feature_group:{group}"))


class FeatureStore:
    """
    Feature store providing feature group management and serving.
    """

    def __init__(self, backend: FeatureBackend | None = None):
        self._backend = backend or LocalFeatureBackend()
        self._groups: dict[str, FeatureGroup] = {}

    def create_feature_group(
        self,
        name: str,
        entity_key: str = "entity_id",
        features: list[FeatureDefinition] | None = None,
        description: str = "",
        ttl_seconds: int = 0,
        tags: dict[str, str] | None = None,
    ) -> FeatureGroup:
        """Create a new feature group."""
        group = FeatureGroup(
            name=name,
            entity_key=entity_key,
            features=features or [],
            description=description,
            ttl_seconds=ttl_seconds,
            tags=tags or {},
        )
        self._groups[name] = group
        logger.info("Created feature group", name=name, num_features=len(group.features))
        return group

    def get_feature_group(self, name: str) -> Optional[FeatureGroup]:
        return self._groups.get(name)

    def list_feature_groups(self) -> list[FeatureGroup]:
        return sorted(self._groups.values(), key=lambda g: g.name)

    def add_feature(self, group_name: str, feature: FeatureDefinition) -> Optional[FeatureGroup]:
        """Add a feature to an existing group."""
        group = self._groups.get(group_name)
        if not group:
            return None
        group.features.append(feature)
        group.updated_at = datetime.utcnow()
        return group

    def ingest(self, group_name: str, entity_id: str, features: dict[str, Any]) -> None:
        """Ingest feature values for an entity."""
        group = self._groups.get(group_name)
        ttl = group.ttl_seconds if group else 0
        self._backend.set(group_name, entity_id, features, ttl=ttl)

    def ingest_batch(self, group_name: str, data: dict[str, dict[str, Any]]) -> int:
        """Ingest features for multiple entities. Returns count ingested."""
        count = 0
        for entity_id, features in data.items():
            self.ingest(group_name, entity_id, features)
            count += 1
        logger.info("Batch ingested", group=group_name, count=count)
        return count

    def get_features(self, group_name: str, entity_id: str, feature_names: list[str] | None = None) -> dict[str, Any]:
        """Retrieve features for an entity."""
        return self._backend.get(group_name, entity_id, feature_names)

    def get_features_batch(self, group_name: str, entity_ids: list[str], feature_names: list[str] | None = None) -> dict[str, dict[str, Any]]:
        """Retrieve features for multiple entities."""
        return {
            eid: self._backend.get(group_name, eid, feature_names)
            for eid in entity_ids
        }

    def delete_entity(self, group_name: str, entity_id: str) -> bool:
        return self._backend.delete(group_name, entity_id)

    def list_entities(self, group_name: str) -> list[str]:
        return self._backend.list_entities(group_name)
