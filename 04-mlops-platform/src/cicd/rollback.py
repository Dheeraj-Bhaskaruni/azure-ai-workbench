"""
Automated rollback with metric monitoring.
"""
from __future__ import annotations

import uuid
from datetime import datetime
from enum import Enum
from typing import Any, Callable, Optional

from pydantic import BaseModel, Field

from src.config.logging_config import get_logger

logger = get_logger(__name__)


class RollbackReason(str, Enum):
    PERFORMANCE_DEGRADATION = "performance_degradation"
    ERROR_RATE_SPIKE = "error_rate_spike"
    LATENCY_INCREASE = "latency_increase"
    HEALTH_CHECK_FAILURE = "health_check_failure"
    MANUAL = "manual"
    DRIFT_DETECTED = "drift_detected"


class RollbackPolicy(BaseModel):
    """Defines when and how to roll back."""
    max_error_rate: float = 0.05
    max_latency_p99_ms: float = 500.0
    min_success_rate: float = 0.95
    performance_drop_threshold: float = 0.1
    evaluation_window_seconds: int = 300
    cooldown_seconds: int = 600
    auto_rollback_enabled: bool = True
    max_consecutive_failures: int = 3
    custom_checks: list[str] = Field(default_factory=list)


class RollbackEvent(BaseModel):
    """Record of a rollback event."""
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    deployment_id: str
    model_name: str
    from_version: str
    to_version: str
    reason: RollbackReason
    triggered_by: str = "system"  # system or username
    metrics_snapshot: dict[str, float] = Field(default_factory=dict)
    details: str = ""
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class MetricWindow(BaseModel):
    """A sliding window of metric observations."""
    values: list[float] = Field(default_factory=list)
    timestamps: list[datetime] = Field(default_factory=list)
    max_size: int = 100

    def add(self, value: float) -> None:
        self.values.append(value)
        self.timestamps.append(datetime.utcnow())
        if len(self.values) > self.max_size:
            self.values.pop(0)
            self.timestamps.pop(0)

    @property
    def mean(self) -> float:
        return sum(self.values) / len(self.values) if self.values else 0.0

    @property
    def latest(self) -> float | None:
        return self.values[-1] if self.values else None

    @property
    def max_value(self) -> float | None:
        return max(self.values) if self.values else None

    @property
    def min_value(self) -> float | None:
        return min(self.values) if self.values else None


MetricProvider = Callable[[str], dict[str, float]]


class RollbackMonitor:
    """
    Monitors deployment health and triggers automatic rollback
    when metrics breach configured thresholds.
    """

    def __init__(self, policy: RollbackPolicy | None = None):
        self._policy = policy or RollbackPolicy()
        self._metric_windows: dict[str, dict[str, MetricWindow]] = {}  # deployment_id -> {metric: window}
        self._events: list[RollbackEvent] = []
        self._consecutive_failures: dict[str, int] = {}
        self._rollback_callback: Optional[Callable[[str], None]] = None
        self._last_rollback: dict[str, datetime] = {}

    def set_policy(self, policy: RollbackPolicy) -> None:
        self._policy = policy

    def set_rollback_callback(self, callback: Callable[[str], None]) -> None:
        """Set callback to execute when rollback is triggered."""
        self._rollback_callback = callback

    def record_metrics(self, deployment_id: str, metrics: dict[str, float]) -> None:
        """Record current metrics for a deployment."""
        if deployment_id not in self._metric_windows:
            self._metric_windows[deployment_id] = {}

        for name, value in metrics.items():
            if name not in self._metric_windows[deployment_id]:
                self._metric_windows[deployment_id][name] = MetricWindow()
            self._metric_windows[deployment_id][name].add(value)

    def check_health(
        self,
        deployment_id: str,
        model_name: str,
        current_version: str,
        previous_version: str,
    ) -> Optional[RollbackEvent]:
        """
        Check deployment health against policy thresholds.
        Returns a RollbackEvent if rollback should be triggered, else None.
        """
        windows = self._metric_windows.get(deployment_id, {})
        if not windows:
            return None

        # Check cooldown
        last = self._last_rollback.get(deployment_id)
        if last and (datetime.utcnow() - last).total_seconds() < self._policy.cooldown_seconds:
            return None

        violations: list[tuple[RollbackReason, str, dict[str, float]]] = []

        # Error rate check
        error_window = windows.get("error_rate")
        if error_window and error_window.mean > self._policy.max_error_rate:
            violations.append((
                RollbackReason.ERROR_RATE_SPIKE,
                f"Error rate {error_window.mean:.4f} exceeds max {self._policy.max_error_rate}",
                {"error_rate": error_window.mean},
            ))

        # Latency check
        latency_window = windows.get("latency_p99_ms")
        if latency_window and latency_window.mean > self._policy.max_latency_p99_ms:
            violations.append((
                RollbackReason.LATENCY_INCREASE,
                f"P99 latency {latency_window.mean:.1f}ms exceeds max {self._policy.max_latency_p99_ms}ms",
                {"latency_p99_ms": latency_window.mean},
            ))

        # Success rate check
        success_window = windows.get("success_rate")
        if success_window and success_window.mean < self._policy.min_success_rate:
            violations.append((
                RollbackReason.PERFORMANCE_DEGRADATION,
                f"Success rate {success_window.mean:.4f} below min {self._policy.min_success_rate}",
                {"success_rate": success_window.mean},
            ))

        # Performance drop check
        perf_window = windows.get("performance_score")
        baseline_window = windows.get("baseline_performance_score")
        if perf_window and baseline_window and baseline_window.mean > 0:
            drop = (baseline_window.mean - perf_window.mean) / baseline_window.mean
            if drop > self._policy.performance_drop_threshold:
                violations.append((
                    RollbackReason.PERFORMANCE_DEGRADATION,
                    f"Performance dropped by {drop:.2%}",
                    {"performance_score": perf_window.mean, "baseline": baseline_window.mean},
                ))

        if not violations:
            self._consecutive_failures[deployment_id] = 0
            return None

        # Track consecutive failures
        count = self._consecutive_failures.get(deployment_id, 0) + 1
        self._consecutive_failures[deployment_id] = count

        if not self._policy.auto_rollback_enabled:
            logger.warning("Health check violations (auto-rollback disabled)", deployment_id=deployment_id, violations=len(violations))
            return None

        if count < self._policy.max_consecutive_failures:
            logger.warning("Health check failure", deployment_id=deployment_id, consecutive=count)
            return None

        # Trigger rollback
        reason, detail, snapshot = violations[0]
        event = RollbackEvent(
            deployment_id=deployment_id,
            model_name=model_name,
            from_version=current_version,
            to_version=previous_version,
            reason=reason,
            details=detail,
            metrics_snapshot=snapshot,
        )
        self._events.append(event)
        self._last_rollback[deployment_id] = datetime.utcnow()
        self._consecutive_failures[deployment_id] = 0

        logger.error(
            "Rollback triggered",
            deployment_id=deployment_id,
            reason=reason.value,
            from_version=current_version,
            to_version=previous_version,
        )

        if self._rollback_callback:
            self._rollback_callback(deployment_id)

        return event

    def manual_rollback(
        self,
        deployment_id: str,
        model_name: str,
        current_version: str,
        previous_version: str,
        triggered_by: str,
        reason: str = "",
    ) -> RollbackEvent:
        """Trigger a manual rollback."""
        event = RollbackEvent(
            deployment_id=deployment_id,
            model_name=model_name,
            from_version=current_version,
            to_version=previous_version,
            reason=RollbackReason.MANUAL,
            triggered_by=triggered_by,
            details=reason,
        )
        self._events.append(event)
        logger.info("Manual rollback", deployment_id=deployment_id, triggered_by=triggered_by)

        if self._rollback_callback:
            self._rollback_callback(deployment_id)

        return event

    def get_events(self, deployment_id: str | None = None) -> list[RollbackEvent]:
        events = self._events
        if deployment_id:
            events = [e for e in events if e.deployment_id == deployment_id]
        return sorted(events, key=lambda e: e.timestamp, reverse=True)

    def get_metric_summary(self, deployment_id: str) -> dict[str, dict[str, float | None]]:
        """Get summary of all metric windows for a deployment."""
        windows = self._metric_windows.get(deployment_id, {})
        return {
            name: {
                "mean": w.mean,
                "latest": w.latest,
                "min": w.min_value,
                "max": w.max_value,
                "count": len(w.values),
            }
            for name, w in windows.items()
        }
