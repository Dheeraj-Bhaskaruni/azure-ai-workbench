"""Lightweight event bus for cross-service communication.

In production, this would be Azure Service Bus or Event Grid.
For local dev, uses an in-process pub/sub with optional Redis backing.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Coroutine, Optional
from uuid import uuid4

logger = logging.getLogger(__name__)


@dataclass
class Event:
    """Platform event that flows between services."""

    type: str
    source: str
    data: dict[str, Any] = field(default_factory=dict)
    id: str = field(default_factory=lambda: str(uuid4()))
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "type": self.type,
            "source": self.source,
            "data": self.data,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Event":
        return cls(**d)


# Event types
DATA_INGESTED = "data.ingested"
DATA_CLEANED = "data.cleaned"
DATA_ENRICHED = "data.enriched"
MODEL_TRAINED = "model.trained"
MODEL_REGISTERED = "model.registered"
MODEL_PROMOTED = "model.promoted"
MODEL_DEPLOYED = "model.deployed"
MODEL_DEGRADED = "model.degraded"
EVALUATION_COMPLETE = "evaluation.complete"
RAG_INDEX_UPDATED = "rag.index_updated"
PIPELINE_STARTED = "pipeline.started"
PIPELINE_COMPLETED = "pipeline.completed"
PIPELINE_FAILED = "pipeline.failed"

EventHandler = Callable[[Event], Coroutine[Any, Any, None]]


class EventBus:
    """In-process event bus with async handlers."""

    def __init__(self) -> None:
        self._handlers: dict[str, list[EventHandler]] = {}
        self._history: list[Event] = []
        self._max_history = 1000

    def subscribe(self, event_type: str, handler: EventHandler) -> None:
        """Subscribe a handler to an event type."""
        if event_type not in self._handlers:
            self._handlers[event_type] = []
        self._handlers[event_type].append(handler)
        logger.info("Subscribed to %s", event_type)

    async def publish(self, event: Event) -> None:
        """Publish an event to all subscribers."""
        self._history.append(event)
        if len(self._history) > self._max_history:
            self._history = self._history[-self._max_history:]

        handlers = self._handlers.get(event.type, [])
        wildcard_handlers = self._handlers.get("*", [])

        logger.info(
            "Event published: %s from %s (%d handlers)",
            event.type, event.source, len(handlers) + len(wildcard_handlers),
        )

        for handler in handlers + wildcard_handlers:
            try:
                await handler(event)
            except Exception as e:
                logger.error("Handler failed for %s: %s", event.type, e)

    def get_history(self, event_type: Optional[str] = None, limit: int = 50) -> list[dict]:
        """Get recent event history."""
        events = self._history
        if event_type:
            events = [e for e in events if e.type == event_type]
        return [e.to_dict() for e in events[-limit:]]


class RedisEventBus(EventBus):
    """Redis-backed event bus for multi-process communication."""

    def __init__(self, redis_url: str = "redis://localhost:6379/0") -> None:
        super().__init__()
        self._redis_url = redis_url
        self._channel = "platform:events"

    async def publish(self, event: Event) -> None:
        """Publish to both local handlers and Redis."""
        await super().publish(event)
        try:
            import redis.asyncio as aioredis
            r = aioredis.from_url(self._redis_url)
            await r.publish(self._channel, json.dumps(event.to_dict()))
            await r.close()
        except Exception as e:
            logger.warning("Redis publish failed (falling back to local): %s", e)
