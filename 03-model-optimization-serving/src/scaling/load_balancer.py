"""Load balancing algorithms for distributing requests across replicas."""

from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass
class Backend:
    """A backend server instance."""

    id: str
    host: str
    port: int
    weight: int = 1
    healthy: bool = True
    active_connections: int = 0
    total_requests: int = 0
    total_errors: int = 0
    avg_latency_ms: float = 0.0
    last_health_check: float = field(default_factory=time.time)

    @property
    def address(self) -> str:
        """Return the full address string."""
        return f"{self.host}:{self.port}"

    @property
    def error_rate(self) -> float:
        """Return the error rate."""
        if self.total_requests == 0:
            return 0.0
        return self.total_errors / self.total_requests


class LoadBalancer(ABC):
    """Abstract load balancer base class."""

    def __init__(self) -> None:
        self._backends: list[Backend] = []

    def add_backend(self, backend: Backend) -> None:
        """Register a backend server."""
        self._backends.append(backend)
        logger.info("Added backend: %s", backend.address)

    def remove_backend(self, backend_id: str) -> None:
        """Remove a backend by ID."""
        self._backends = [b for b in self._backends if b.id != backend_id]
        logger.info("Removed backend: %s", backend_id)

    def get_healthy_backends(self) -> list[Backend]:
        """Return all healthy backends."""
        return [b for b in self._backends if b.healthy]

    @abstractmethod
    def select_backend(self) -> Optional[Backend]:
        """Select a backend to handle the next request.

        Returns:
            Selected Backend, or None if no healthy backends available.
        """
        ...

    def record_request_start(self, backend: Backend) -> None:
        """Record that a request has started on a backend."""
        backend.active_connections += 1
        backend.total_requests += 1

    def record_request_end(
        self, backend: Backend, latency_ms: float, error: bool = False
    ) -> None:
        """Record that a request has completed."""
        backend.active_connections = max(0, backend.active_connections - 1)
        if error:
            backend.total_errors += 1
        # Exponential moving average for latency
        alpha = 0.1
        backend.avg_latency_ms = (
            alpha * latency_ms + (1 - alpha) * backend.avg_latency_ms
        )

    @property
    def backends(self) -> list[Backend]:
        """Return all registered backends."""
        return list(self._backends)


class RoundRobinBalancer(LoadBalancer):
    """Round-robin load balancer distributing requests evenly."""

    def __init__(self) -> None:
        super().__init__()
        self._index = 0

    def select_backend(self) -> Optional[Backend]:
        """Select the next healthy backend in round-robin order."""
        healthy = self.get_healthy_backends()
        if not healthy:
            logger.warning("No healthy backends available")
            return None

        backend = healthy[self._index % len(healthy)]
        self._index = (self._index + 1) % len(healthy)
        return backend


class LeastConnectionsBalancer(LoadBalancer):
    """Least-connections load balancer selecting the least busy backend."""

    def select_backend(self) -> Optional[Backend]:
        """Select the healthy backend with the fewest active connections."""
        healthy = self.get_healthy_backends()
        if not healthy:
            logger.warning("No healthy backends available")
            return None

        return min(healthy, key=lambda b: b.active_connections)


class WeightedRoundRobinBalancer(LoadBalancer):
    """Weighted round-robin balancer respecting backend weights."""

    def __init__(self) -> None:
        super().__init__()
        self._current_weight = 0
        self._index = -1

    def select_backend(self) -> Optional[Backend]:
        """Select backend using weighted round-robin algorithm."""
        healthy = self.get_healthy_backends()
        if not healthy:
            return None

        max_weight = max(b.weight for b in healthy)
        gcd_weight = self._gcd_weights(healthy)

        while True:
            self._index = (self._index + 1) % len(healthy)
            if self._index == 0:
                self._current_weight -= gcd_weight
                if self._current_weight <= 0:
                    self._current_weight = max_weight

            if healthy[self._index].weight >= self._current_weight:
                return healthy[self._index]

    @staticmethod
    def _gcd_weights(backends: list[Backend]) -> int:
        """Compute GCD of all backend weights."""
        from math import gcd
        from functools import reduce
        weights = [b.weight for b in backends]
        return reduce(gcd, weights)


def create_load_balancer(algorithm: str = "least_connections") -> LoadBalancer:
    """Factory function to create a load balancer.

    Args:
        algorithm: One of 'round_robin', 'least_connections', 'weighted_round_robin'.

    Returns:
        A LoadBalancer instance.
    """
    balancers = {
        "round_robin": RoundRobinBalancer,
        "least_connections": LeastConnectionsBalancer,
        "weighted_round_robin": WeightedRoundRobinBalancer,
    }

    cls = balancers.get(algorithm)
    if cls is None:
        raise ValueError(
            f"Unknown algorithm: {algorithm}. Choose from {list(balancers.keys())}"
        )

    return cls()
