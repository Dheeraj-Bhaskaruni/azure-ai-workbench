"""
Alert manager with deduplication and multiple notification channels.
"""
from __future__ import annotations

import hashlib
import uuid
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Callable, Optional

from pydantic import BaseModel, Field

from src.config.logging_config import get_logger

logger = get_logger(__name__)


class AlertSeverity(str, Enum):
    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


class AlertStatus(str, Enum):
    ACTIVE = "active"
    ACKNOWLEDGED = "acknowledged"
    RESOLVED = "resolved"
    SUPPRESSED = "suppressed"


class Alert(BaseModel):
    """A single alert."""
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    title: str
    description: str
    severity: AlertSeverity
    source: str  # e.g., "drift_detector", "quality_monitor", "rollback_monitor"
    model_name: str = ""
    model_version: str = ""
    status: AlertStatus = AlertStatus.ACTIVE
    fingerprint: str = ""  # For deduplication
    count: int = 1
    first_seen: datetime = Field(default_factory=datetime.utcnow)
    last_seen: datetime = Field(default_factory=datetime.utcnow)
    acknowledged_by: Optional[str] = None
    resolved_at: Optional[datetime] = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    notifications_sent: list[str] = Field(default_factory=list)


NotificationHandler = Callable[[Alert], bool]


class AlertManager:
    """
    Manages alerts with deduplication, cooldown, and notification routing.
    """

    def __init__(self, cooldown_seconds: int = 3600, max_alerts: int = 10_000):
        self._alerts: dict[str, Alert] = {}  # fingerprint -> alert
        self._alerts_by_id: dict[str, Alert] = {}
        self._cooldown = timedelta(seconds=cooldown_seconds)
        self._max_alerts = max_alerts
        self._handlers: dict[str, NotificationHandler] = {}
        self._suppression_rules: list[Callable[[Alert], bool]] = []

    def register_handler(self, name: str, handler: NotificationHandler) -> None:
        """Register a notification handler (e.g., Slack, PagerDuty, email)."""
        self._handlers[name] = handler

    def add_suppression_rule(self, rule: Callable[[Alert], bool]) -> None:
        """Add a rule that suppresses alerts. Returns True if alert should be suppressed."""
        self._suppression_rules.append(rule)

    def _compute_fingerprint(self, title: str, source: str, model_name: str) -> str:
        """Compute a deduplication fingerprint."""
        raw = f"{title}:{source}:{model_name}"
        return hashlib.md5(raw.encode()).hexdigest()

    def fire(
        self,
        title: str,
        description: str,
        severity: AlertSeverity,
        source: str,
        model_name: str = "",
        model_version: str = "",
        **metadata: Any,
    ) -> Alert:
        """
        Fire an alert. Deduplicates by fingerprint and respects cooldown.
        """
        fingerprint = self._compute_fingerprint(title, source, model_name)

        # Check suppression
        candidate = Alert(
            title=title,
            description=description,
            severity=severity,
            source=source,
            model_name=model_name,
            model_version=model_version,
            fingerprint=fingerprint,
            metadata=metadata,
        )

        for rule in self._suppression_rules:
            if rule(candidate):
                candidate.status = AlertStatus.SUPPRESSED
                logger.info("Alert suppressed", title=title, source=source)
                return candidate

        # Check for existing alert (dedup)
        existing = self._alerts.get(fingerprint)
        if existing and existing.status == AlertStatus.ACTIVE:
            # Within cooldown -> increment count
            if (datetime.utcnow() - existing.last_seen) < self._cooldown:
                existing.count += 1
                existing.last_seen = datetime.utcnow()
                logger.info("Alert deduplicated", title=title, count=existing.count)
                return existing

        # New alert
        candidate.fingerprint = fingerprint
        self._alerts[fingerprint] = candidate
        self._alerts_by_id[candidate.id] = candidate

        # Evict old alerts if needed
        if len(self._alerts_by_id) > self._max_alerts:
            oldest_id = min(self._alerts_by_id, key=lambda k: self._alerts_by_id[k].first_seen)
            old_alert = self._alerts_by_id.pop(oldest_id)
            self._alerts.pop(old_alert.fingerprint, None)

        # Send notifications
        self._notify(candidate)

        logger.warning("Alert fired", title=title, severity=severity.value, source=source, model=model_name)
        return candidate

    def _notify(self, alert: Alert) -> None:
        """Send alert to all registered handlers."""
        for name, handler in self._handlers.items():
            try:
                sent = handler(alert)
                if sent:
                    alert.notifications_sent.append(name)
            except Exception as e:
                logger.error("Notification handler failed", handler=name, error=str(e))

    def acknowledge(self, alert_id: str, by: str) -> Optional[Alert]:
        """Acknowledge an alert."""
        alert = self._alerts_by_id.get(alert_id)
        if alert:
            alert.status = AlertStatus.ACKNOWLEDGED
            alert.acknowledged_by = by
            logger.info("Alert acknowledged", alert_id=alert_id, by=by)
        return alert

    def resolve(self, alert_id: str) -> Optional[Alert]:
        """Resolve an alert."""
        alert = self._alerts_by_id.get(alert_id)
        if alert:
            alert.status = AlertStatus.RESOLVED
            alert.resolved_at = datetime.utcnow()
            logger.info("Alert resolved", alert_id=alert_id)
        return alert

    def get_alert(self, alert_id: str) -> Optional[Alert]:
        return self._alerts_by_id.get(alert_id)

    def get_active_alerts(
        self,
        model_name: str | None = None,
        severity: AlertSeverity | None = None,
    ) -> list[Alert]:
        """Get all active (unresolved) alerts."""
        results = [a for a in self._alerts_by_id.values() if a.status in {AlertStatus.ACTIVE, AlertStatus.ACKNOWLEDGED}]
        if model_name:
            results = [a for a in results if a.model_name == model_name]
        if severity:
            results = [a for a in results if a.severity == severity]
        return sorted(results, key=lambda a: a.last_seen, reverse=True)

    def get_alert_history(
        self,
        model_name: str | None = None,
        limit: int = 100,
    ) -> list[Alert]:
        """Get all alerts including resolved."""
        results = list(self._alerts_by_id.values())
        if model_name:
            results = [a for a in results if a.model_name == model_name]
        return sorted(results, key=lambda a: a.last_seen, reverse=True)[:limit]

    def get_summary(self) -> dict[str, Any]:
        """Get alert summary statistics."""
        all_alerts = list(self._alerts_by_id.values())
        active = [a for a in all_alerts if a.status == AlertStatus.ACTIVE]
        return {
            "total": len(all_alerts),
            "active": len(active),
            "acknowledged": len([a for a in all_alerts if a.status == AlertStatus.ACKNOWLEDGED]),
            "resolved": len([a for a in all_alerts if a.status == AlertStatus.RESOLVED]),
            "critical": len([a for a in active if a.severity == AlertSeverity.CRITICAL]),
            "warning": len([a for a in active if a.severity == AlertSeverity.WARNING]),
            "info": len([a for a in active if a.severity == AlertSeverity.INFO]),
        }


def create_slack_handler(webhook_url: str) -> NotificationHandler:
    """Create a Slack notification handler."""

    def handler(alert: Alert) -> bool:
        import json
        import urllib.request

        emoji = {"critical": ":red_circle:", "warning": ":warning:", "info": ":information_source:"}.get(alert.severity.value, ":bell:")
        payload = {
            "text": f"{emoji} *{alert.title}*\n{alert.description}\nModel: {alert.model_name} | Severity: {alert.severity.value}",
        }
        req = urllib.request.Request(
            webhook_url,
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            urllib.request.urlopen(req, timeout=10)
            return True
        except Exception as e:
            logger.error("Slack notification failed", error=str(e))
            return False

    return handler


def create_pagerduty_handler(api_key: str) -> NotificationHandler:
    """Create a PagerDuty notification handler for critical alerts."""

    def handler(alert: Alert) -> bool:
        if alert.severity != AlertSeverity.CRITICAL:
            return False

        import json
        import urllib.request

        payload = {
            "routing_key": api_key,
            "event_action": "trigger",
            "payload": {
                "summary": f"{alert.title} - {alert.model_name}",
                "severity": "critical",
                "source": alert.source,
                "custom_details": {
                    "description": alert.description,
                    "model_name": alert.model_name,
                    "model_version": alert.model_version,
                },
            },
        }
        req = urllib.request.Request(
            "https://events.pagerduty.com/v2/enqueue",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            urllib.request.urlopen(req, timeout=10)
            return True
        except Exception as e:
            logger.error("PagerDuty notification failed", error=str(e))
            return False

    return handler
