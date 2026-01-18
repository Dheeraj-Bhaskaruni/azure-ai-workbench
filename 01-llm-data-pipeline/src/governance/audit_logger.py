"""Immutable audit log for all data operations."""

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from src.config.logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class AuditEvent:
    """A single audit log entry."""

    event_id: str
    action: str
    user: str
    details: dict[str, Any]
    timestamp: datetime
    previous_hash: str
    event_hash: str


class AuditLogger:
    """Immutable audit log with hash chain verification."""

    def __init__(self) -> None:
        self._events: list[AuditEvent] = []
        self._last_hash: str = "0" * 64

    def _compute_hash(self, action: str, user: str, details: dict, timestamp: datetime, prev_hash: str) -> str:
        payload = json.dumps({
            "action": action, "user": user, "details": details,
            "timestamp": timestamp.isoformat(), "previous_hash": prev_hash,
        }, sort_keys=True, default=str)
        return hashlib.sha256(payload.encode()).hexdigest()

    def log_event(self, action: str, user: str, details: dict[str, Any] | None = None) -> AuditEvent:
        """Log an audit event with hash chain integrity."""
        timestamp = datetime.utcnow()
        details = details or {}
        event_hash = self._compute_hash(action, user, details, timestamp, self._last_hash)
        event = AuditEvent(
            event_id=event_hash[:12],
            action=action,
            user=user,
            details=details,
            timestamp=timestamp,
            previous_hash=self._last_hash,
            event_hash=event_hash,
        )
        self._events.append(event)
        self._last_hash = event_hash
        logger.info("audit_event", action=action, user=user, event_id=event.event_id)
        return event

    def query_events(
        self,
        action: str | None = None,
        user: str | None = None,
        since: datetime | None = None,
        until: datetime | None = None,
        limit: int = 100,
    ) -> list[AuditEvent]:
        """Query audit events with filters."""
        results = self._events
        if action:
            results = [e for e in results if e.action == action]
        if user:
            results = [e for e in results if e.user == user]
        if since:
            results = [e for e in results if e.timestamp >= since]
        if until:
            results = [e for e in results if e.timestamp <= until]
        return results[-limit:]

    def verify_chain(self) -> bool:
        """Verify the integrity of the hash chain."""
        prev_hash = "0" * 64
        for event in self._events:
            if event.previous_hash != prev_hash:
                logger.error("chain_broken", event_id=event.event_id)
                return False
            expected = self._compute_hash(
                event.action, event.user, event.details, event.timestamp, prev_hash,
            )
            if event.event_hash != expected:
                logger.error("hash_mismatch", event_id=event.event_id)
                return False
            prev_hash = event.event_hash
        return True

    def export_log(self) -> list[dict[str, Any]]:
        """Export full audit log as list of dicts."""
        return [
            {
                "event_id": e.event_id, "action": e.action, "user": e.user,
                "details": e.details, "timestamp": e.timestamp.isoformat(),
                "event_hash": e.event_hash,
            }
            for e in self._events
        ]
