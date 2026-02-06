"""Autoscaling logic with Kubernetes HPA integration."""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field
from typing import Any, Optional

logger = logging.getLogger(__name__)


@dataclass
class ScalingMetrics:
    """Current metrics used for scaling decisions."""

    gpu_utilization: float = 0.0
    cpu_utilization: float = 0.0
    memory_utilization: float = 0.0
    requests_per_second: float = 0.0
    avg_latency_ms: float = 0.0
    p99_latency_ms: float = 0.0
    queue_depth: int = 0
    active_connections: int = 0
    error_rate: float = 0.0
    timestamp: float = field(default_factory=time.time)


@dataclass
class ScalingDecision:
    """Result of a scaling evaluation."""

    action: str  # "scale_up", "scale_down", "no_change"
    current_replicas: int
    desired_replicas: int
    reason: str
    metrics: ScalingMetrics
    timestamp: float = field(default_factory=time.time)


class AutoScaler:
    """Autoscaling logic for model serving replicas.

    Implements a Kubernetes HPA-compatible scaling algorithm that
    considers GPU utilization, request rate, latency, and queue depth.
    """

    def __init__(
        self,
        min_replicas: int = 1,
        max_replicas: int = 10,
        target_gpu_utilization: float = 0.75,
        target_rps_per_replica: float = 100.0,
        target_p99_latency_ms: float = 500.0,
        scale_up_cooldown_s: int = 60,
        scale_down_cooldown_s: int = 300,
        scale_up_threshold: float = 0.8,
        scale_down_threshold: float = 0.3,
    ) -> None:
        self.min_replicas = min_replicas
        self.max_replicas = max_replicas
        self.target_gpu_utilization = target_gpu_utilization
        self.target_rps_per_replica = target_rps_per_replica
        self.target_p99_latency_ms = target_p99_latency_ms
        self.scale_up_cooldown_s = scale_up_cooldown_s
        self.scale_down_cooldown_s = scale_down_cooldown_s
        self.scale_up_threshold = scale_up_threshold
        self.scale_down_threshold = scale_down_threshold

        self._current_replicas = min_replicas
        self._last_scale_up: float = 0.0
        self._last_scale_down: float = 0.0
        self._metrics_history: list[ScalingMetrics] = []

    def evaluate(self, metrics: ScalingMetrics) -> ScalingDecision:
        """Evaluate current metrics and decide on scaling action.

        Uses a multi-signal approach considering:
        1. GPU utilization
        2. Request rate vs capacity
        3. P99 latency vs target
        4. Queue depth

        Args:
            metrics: Current system metrics.

        Returns:
            ScalingDecision with the recommended action.
        """
        self._metrics_history.append(metrics)
        if len(self._metrics_history) > 60:
            self._metrics_history = self._metrics_history[-60:]

        now = time.time()

        desired_by_gpu = self._desired_by_gpu(metrics)
        desired_by_rps = self._desired_by_rps(metrics)
        desired_by_latency = self._desired_by_latency(metrics)
        desired_by_queue = self._desired_by_queue(metrics)

        desired = max(desired_by_gpu, desired_by_rps, desired_by_latency, desired_by_queue)
        desired = max(self.min_replicas, min(self.max_replicas, desired))

        if desired > self._current_replicas:
            if now - self._last_scale_up < self.scale_up_cooldown_s:
                return ScalingDecision(
                    action="no_change",
                    current_replicas=self._current_replicas,
                    desired_replicas=self._current_replicas,
                    reason="Scale-up cooldown active",
                    metrics=metrics,
                )
            self._last_scale_up = now
            reason = (
                f"Scaling up: gpu_desired={desired_by_gpu}, rps_desired={desired_by_rps}, "
                f"latency_desired={desired_by_latency}, queue_desired={desired_by_queue}"
            )
            self._current_replicas = desired
            return ScalingDecision(
                action="scale_up",
                current_replicas=self._current_replicas,
                desired_replicas=desired,
                reason=reason,
                metrics=metrics,
            )

        elif desired < self._current_replicas:
            if now - self._last_scale_down < self.scale_down_cooldown_s:
                return ScalingDecision(
                    action="no_change",
                    current_replicas=self._current_replicas,
                    desired_replicas=self._current_replicas,
                    reason="Scale-down cooldown active",
                    metrics=metrics,
                )
            self._last_scale_down = now
            self._current_replicas = desired
            return ScalingDecision(
                action="scale_down",
                current_replicas=self._current_replicas,
                desired_replicas=desired,
                reason=f"Low utilization: gpu={metrics.gpu_utilization:.2f}, rps={metrics.requests_per_second:.1f}",
                metrics=metrics,
            )

        return ScalingDecision(
            action="no_change",
            current_replicas=self._current_replicas,
            desired_replicas=self._current_replicas,
            reason="Metrics within target range",
            metrics=metrics,
        )

    def _desired_by_gpu(self, metrics: ScalingMetrics) -> int:
        """Calculate desired replicas based on GPU utilization."""
        if metrics.gpu_utilization <= 0:
            return self.min_replicas
        ratio = metrics.gpu_utilization / self.target_gpu_utilization
        return math.ceil(self._current_replicas * ratio)

    def _desired_by_rps(self, metrics: ScalingMetrics) -> int:
        """Calculate desired replicas based on request rate."""
        if metrics.requests_per_second <= 0:
            return self.min_replicas
        return math.ceil(metrics.requests_per_second / self.target_rps_per_replica)

    def _desired_by_latency(self, metrics: ScalingMetrics) -> int:
        """Calculate desired replicas based on P99 latency."""
        if metrics.p99_latency_ms <= self.target_p99_latency_ms:
            return self._current_replicas
        ratio = metrics.p99_latency_ms / self.target_p99_latency_ms
        return math.ceil(self._current_replicas * ratio)

    def _desired_by_queue(self, metrics: ScalingMetrics) -> int:
        """Calculate desired replicas based on queue depth."""
        if metrics.queue_depth <= 10:
            return self._current_replicas
        extra = math.ceil(metrics.queue_depth / 50)
        return self._current_replicas + extra

    @property
    def current_replicas(self) -> int:
        """Return the current replica count."""
        return self._current_replicas

    def generate_hpa_spec(self) -> dict[str, Any]:
        """Generate a Kubernetes HPA specification.

        Returns:
            Dict representing a Kubernetes HPA spec.
        """
        return {
            "apiVersion": "autoscaling/v2",
            "kind": "HorizontalPodAutoscaler",
            "metadata": {
                "name": "model-serving-hpa",
                "namespace": "model-serving",
            },
            "spec": {
                "scaleTargetRef": {
                    "apiVersion": "apps/v1",
                    "kind": "Deployment",
                    "name": "model-serving",
                },
                "minReplicas": self.min_replicas,
                "maxReplicas": self.max_replicas,
                "metrics": [
                    {
                        "type": "Resource",
                        "resource": {
                            "name": "cpu",
                            "target": {
                                "type": "Utilization",
                                "averageUtilization": 70,
                            },
                        },
                    },
                    {
                        "type": "Pods",
                        "pods": {
                            "metric": {"name": "gpu_utilization"},
                            "target": {
                                "type": "AverageValue",
                                "averageValue": f"{int(self.target_gpu_utilization * 100)}",
                            },
                        },
                    },
                ],
                "behavior": {
                    "scaleUp": {
                        "stabilizationWindowSeconds": self.scale_up_cooldown_s,
                        "policies": [
                            {
                                "type": "Pods",
                                "value": 2,
                                "periodSeconds": 60,
                            }
                        ],
                    },
                    "scaleDown": {
                        "stabilizationWindowSeconds": self.scale_down_cooldown_s,
                        "policies": [
                            {
                                "type": "Pods",
                                "value": 1,
                                "periodSeconds": 60,
                            }
                        ],
                    },
                },
            },
        }
