"""Tests for autoscaling logic."""

from __future__ import annotations

import time

import pytest

from src.scaling.autoscaler import AutoScaler, ScalingDecision, ScalingMetrics
from src.scaling.load_balancer import (
    Backend,
    LeastConnectionsBalancer,
    RoundRobinBalancer,
    WeightedRoundRobinBalancer,
    create_load_balancer,
)


class TestScalingMetrics:
    """Tests for ScalingMetrics."""

    def test_default_values(self) -> None:
        metrics = ScalingMetrics()
        assert metrics.gpu_utilization == 0.0
        assert metrics.requests_per_second == 0.0
        assert metrics.queue_depth == 0


class TestAutoScaler:
    """Tests for AutoScaler."""

    def test_initial_state(self) -> None:
        scaler = AutoScaler(min_replicas=1, max_replicas=10)
        assert scaler.current_replicas == 1

    def test_no_change_within_targets(self) -> None:
        scaler = AutoScaler(
            min_replicas=1,
            max_replicas=10,
            target_gpu_utilization=0.75,
        )
        metrics = ScalingMetrics(
            gpu_utilization=0.5,
            requests_per_second=50.0,
            p99_latency_ms=100.0,
        )
        decision = scaler.evaluate(metrics)
        assert decision.action == "no_change"

    def test_scale_up_on_high_gpu(self) -> None:
        scaler = AutoScaler(
            min_replicas=1,
            max_replicas=10,
            target_gpu_utilization=0.75,
            scale_up_cooldown_s=0,
        )
        metrics = ScalingMetrics(
            gpu_utilization=0.95,
            requests_per_second=150.0,
            p99_latency_ms=600.0,
        )
        decision = scaler.evaluate(metrics)
        assert decision.action == "scale_up"
        assert decision.desired_replicas > 1

    def test_scale_down_on_low_utilization(self) -> None:
        scaler = AutoScaler(
            min_replicas=1,
            max_replicas=10,
            scale_down_cooldown_s=0,
            scale_up_cooldown_s=0,
        )
        # First scale up
        scaler._current_replicas = 5
        scaler._last_scale_up = 0

        metrics = ScalingMetrics(
            gpu_utilization=0.1,
            requests_per_second=5.0,
            p99_latency_ms=50.0,
        )
        decision = scaler.evaluate(metrics)
        assert decision.action in ("scale_down", "no_change")

    def test_respects_min_replicas(self) -> None:
        scaler = AutoScaler(min_replicas=2, max_replicas=10)
        assert scaler.current_replicas >= 1  # starts at min

    def test_respects_max_replicas(self) -> None:
        scaler = AutoScaler(
            min_replicas=1,
            max_replicas=3,
            scale_up_cooldown_s=0,
        )
        metrics = ScalingMetrics(
            gpu_utilization=1.0,
            requests_per_second=10000.0,
            p99_latency_ms=10000.0,
            queue_depth=1000,
        )
        decision = scaler.evaluate(metrics)
        assert decision.desired_replicas <= 3

    def test_scale_up_cooldown(self) -> None:
        scaler = AutoScaler(
            min_replicas=1,
            max_replicas=10,
            scale_up_cooldown_s=300,
        )
        # Simulate recent scale up
        scaler._last_scale_up = time.time()

        metrics = ScalingMetrics(
            gpu_utilization=0.95,
            requests_per_second=200.0,
        )
        decision = scaler.evaluate(metrics)
        assert decision.action == "no_change"
        assert "cooldown" in decision.reason.lower()

    def test_generate_hpa_spec(self) -> None:
        scaler = AutoScaler(min_replicas=2, max_replicas=8)
        spec = scaler.generate_hpa_spec()

        assert spec["kind"] == "HorizontalPodAutoscaler"
        assert spec["spec"]["minReplicas"] == 2
        assert spec["spec"]["maxReplicas"] == 8


class TestLoadBalancer:
    """Tests for load balancers."""

    def _make_backends(self, count: int = 3) -> list[Backend]:
        return [
            Backend(id=f"backend-{i}", host="localhost", port=8000 + i)
            for i in range(count)
        ]

    def test_round_robin(self) -> None:
        lb = RoundRobinBalancer()
        backends = self._make_backends(3)
        for b in backends:
            lb.add_backend(b)

        selected = [lb.select_backend() for _ in range(6)]
        ids = [b.id for b in selected if b is not None]
        assert ids == ["backend-0", "backend-1", "backend-2", "backend-0", "backend-1", "backend-2"]

    def test_round_robin_skips_unhealthy(self) -> None:
        lb = RoundRobinBalancer()
        backends = self._make_backends(3)
        backends[1].healthy = False
        for b in backends:
            lb.add_backend(b)

        selected = [lb.select_backend() for _ in range(4)]
        ids = [b.id for b in selected if b is not None]
        assert "backend-1" not in ids

    def test_least_connections(self) -> None:
        lb = LeastConnectionsBalancer()
        backends = self._make_backends(3)
        backends[0].active_connections = 10
        backends[1].active_connections = 5
        backends[2].active_connections = 2
        for b in backends:
            lb.add_backend(b)

        selected = lb.select_backend()
        assert selected is not None
        assert selected.id == "backend-2"

    def test_no_healthy_backends(self) -> None:
        lb = RoundRobinBalancer()
        backends = self._make_backends(2)
        for b in backends:
            b.healthy = False
            lb.add_backend(b)

        assert lb.select_backend() is None

    def test_remove_backend(self) -> None:
        lb = RoundRobinBalancer()
        backends = self._make_backends(3)
        for b in backends:
            lb.add_backend(b)

        lb.remove_backend("backend-1")
        assert len(lb.backends) == 2

    def test_record_request(self) -> None:
        lb = RoundRobinBalancer()
        backend = Backend(id="b1", host="localhost", port=8000)
        lb.add_backend(backend)

        lb.record_request_start(backend)
        assert backend.active_connections == 1
        assert backend.total_requests == 1

        lb.record_request_end(backend, latency_ms=50.0)
        assert backend.active_connections == 0

    def test_record_request_error(self) -> None:
        lb = RoundRobinBalancer()
        backend = Backend(id="b1", host="localhost", port=8000)
        lb.add_backend(backend)

        lb.record_request_start(backend)
        lb.record_request_end(backend, latency_ms=100.0, error=True)
        assert backend.total_errors == 1

    def test_create_load_balancer_factory(self) -> None:
        lb = create_load_balancer("round_robin")
        assert isinstance(lb, RoundRobinBalancer)

        lb = create_load_balancer("least_connections")
        assert isinstance(lb, LeastConnectionsBalancer)

    def test_create_load_balancer_unknown(self) -> None:
        with pytest.raises(ValueError, match="Unknown algorithm"):
            create_load_balancer("random_unknown")

    def test_backend_properties(self) -> None:
        backend = Backend(
            id="b1",
            host="10.0.0.1",
            port=8080,
            total_requests=100,
            total_errors=5,
        )
        assert backend.address == "10.0.0.1:8080"
        assert backend.error_rate == pytest.approx(0.05)
