"""Alert rules and alert manager with webhook notifications."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Optional

import httpx

logger = logging.getLogger(__name__)


class AlertSeverity(str, Enum):
    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


class AlertState(str, Enum):
    FIRING = "firing"
    RESOLVED = "resolved"
    PENDING = "pending"


@dataclass
class Alert:
    """A single alert instance."""

    name: str
    severity: AlertSeverity
    state: AlertState
    message: str
    value: float
    threshold: float
    labels: dict[str, str] = field(default_factory=dict)
    annotations: dict[str, str] = field(default_factory=dict)
    fired_at: float = field(default_factory=time.time)
    resolved_at: Optional[float] = None

    def to_dict(self) -> dict[str, Any]:
        """Convert to a dictionary for serialization."""
        return {
            "name": self.name,
            "severity": self.severity.value,
            "state": self.state.value,
            "message": self.message,
            "value": self.value,
            "threshold": self.threshold,
            "labels": self.labels,
            "annotations": self.annotations,
            "fired_at": self.fired_at,
            "resolved_at": self.resolved_at,
        }


@dataclass
class AlertRule:
    """Definition of an alert rule with condition and thresholds."""

    name: str
    description: str
    severity: AlertSeverity
    condition: Callable[[dict[str, float]], bool]
    threshold: float
    metric_name: str
    cooldown_seconds: int = 300
    for_duration_seconds: int = 0
    labels: dict[str, str] = field(default_factory=dict)
    annotations: dict[str, str] = field(default_factory=dict)
    _last_fired: float = 0.0
    _pending_since: Optional[float] = None


class AlertManager:
    """Manages alert rules, evaluations, and webhook notifications.

    Evaluates metric values against defined rules and sends alerts
    via configurable webhook endpoints.
    """

    def __init__(
        self,
        webhook_url: Optional[str] = None,
        cooldown_seconds: int = 300,
    ) -> None:
        self.webhook_url = webhook_url
        self.cooldown_seconds = cooldown_seconds
        self._rules: list[AlertRule] = []
        self._active_alerts: dict[str, Alert] = {}
        self._alert_history: list[Alert] = []
        self._http_client = httpx.AsyncClient(timeout=10.0)

    def add_rule(self, rule: AlertRule) -> None:
        """Register an alert rule.

        Args:
            rule: The alert rule to add.
        """
        self._rules.append(rule)
        logger.info("Alert rule added: %s (severity=%s)", rule.name, rule.severity.value)

    def add_default_rules(
        self,
        latency_p99_threshold_ms: float = 500.0,
        error_rate_threshold: float = 0.05,
        gpu_memory_threshold: float = 0.90,
    ) -> None:
        """Add default alert rules for common serving metrics.

        Args:
            latency_p99_threshold_ms: P99 latency alert threshold.
            error_rate_threshold: Error rate alert threshold (fraction).
            gpu_memory_threshold: GPU memory utilization threshold (fraction).
        """
        self.add_rule(
            AlertRule(
                name="high_latency_p99",
                description="P99 latency exceeds threshold",
                severity=AlertSeverity.WARNING,
                condition=lambda m: m.get("latency_p99_ms", 0) > latency_p99_threshold_ms,
                threshold=latency_p99_threshold_ms,
                metric_name="latency_p99_ms",
                labels={"component": "inference"},
            )
        )

        self.add_rule(
            AlertRule(
                name="high_error_rate",
                description="Error rate exceeds threshold",
                severity=AlertSeverity.CRITICAL,
                condition=lambda m: m.get("error_rate", 0) > error_rate_threshold,
                threshold=error_rate_threshold,
                metric_name="error_rate",
                labels={"component": "api"},
            )
        )

        self.add_rule(
            AlertRule(
                name="gpu_memory_high",
                description="GPU memory utilization is high",
                severity=AlertSeverity.WARNING,
                condition=lambda m: m.get("gpu_memory_utilization", 0) > gpu_memory_threshold,
                threshold=gpu_memory_threshold,
                metric_name="gpu_memory_utilization",
                labels={"component": "gpu"},
            )
        )

        self.add_rule(
            AlertRule(
                name="model_not_responding",
                description="Model health check failed",
                severity=AlertSeverity.CRITICAL,
                condition=lambda m: not m.get("model_healthy", True),
                threshold=0,
                metric_name="model_healthy",
                labels={"component": "model"},
            )
        )

    async def evaluate(self, metrics: dict[str, float]) -> list[Alert]:
        """Evaluate all rules against current metrics.

        Args:
            metrics: Dict of metric name to current value.

        Returns:
            List of newly fired or resolved alerts.
        """
        new_alerts: list[Alert] = []
        now = time.time()

        for rule in self._rules:
            try:
                is_firing = rule.condition(metrics)
            except Exception as e:
                logger.warning("Error evaluating rule %s: %s", rule.name, e)
                continue

            if is_firing:
                if rule.name in self._active_alerts:
                    continue

                if now - rule._last_fired < rule.cooldown_seconds:
                    continue

                if rule.for_duration_seconds > 0:
                    if rule._pending_since is None:
                        rule._pending_since = now
                        continue
                    elif now - rule._pending_since < rule.for_duration_seconds:
                        continue

                metric_value = metrics.get(rule.metric_name, 0.0)
                alert = Alert(
                    name=rule.name,
                    severity=rule.severity,
                    state=AlertState.FIRING,
                    message=rule.description,
                    value=metric_value,
                    threshold=rule.threshold,
                    labels=rule.labels,
                    annotations=rule.annotations,
                )

                self._active_alerts[rule.name] = alert
                self._alert_history.append(alert)
                rule._last_fired = now
                rule._pending_since = None
                new_alerts.append(alert)

                logger.warning(
                    "Alert FIRING: %s (value=%.4f, threshold=%.4f)",
                    rule.name,
                    metric_value,
                    rule.threshold,
                )

                await self._send_webhook(alert)

            else:
                rule._pending_since = None
                if rule.name in self._active_alerts:
                    alert = self._active_alerts.pop(rule.name)
                    alert.state = AlertState.RESOLVED
                    alert.resolved_at = now
                    new_alerts.append(alert)

                    logger.info("Alert RESOLVED: %s", rule.name)
                    await self._send_webhook(alert)

        return new_alerts

    async def _send_webhook(self, alert: Alert) -> None:
        """Send alert notification via webhook.

        Args:
            alert: The alert to send.
        """
        if self.webhook_url is None:
            return

        payload = {
            "version": "1",
            "status": alert.state.value,
            "alerts": [alert.to_dict()],
        }

        try:
            response = await self._http_client.post(
                self.webhook_url,
                json=payload,
                headers={"Content-Type": "application/json"},
            )
            if response.status_code >= 400:
                logger.error(
                    "Webhook failed: status=%d, body=%s",
                    response.status_code,
                    response.text,
                )
        except Exception as e:
            logger.error("Webhook error: %s", e)

    @property
    def active_alerts(self) -> list[Alert]:
        """Return currently active (firing) alerts."""
        return list(self._active_alerts.values())

    @property
    def alert_history(self) -> list[Alert]:
        """Return complete alert history."""
        return list(self._alert_history)

    async def close(self) -> None:
        """Close the HTTP client."""
        await self._http_client.aclose()
