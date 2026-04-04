"""Service registry — tracks health and endpoints of all platform services."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional

import httpx


class ServiceStatus(str, Enum):
    HEALTHY = "healthy"
    UNHEALTHY = "unhealthy"
    UNKNOWN = "unknown"
    STARTING = "starting"


@dataclass
class ServiceInfo:
    name: str
    url: str
    health_endpoint: str = "/health"
    status: ServiceStatus = ServiceStatus.UNKNOWN
    last_check: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)
    response_time_ms: float = 0.0


class ServiceRegistry:
    """Tracks all microservices and their health status."""

    def __init__(self) -> None:
        self._services: dict[str, ServiceInfo] = {}

    def register(
        self,
        name: str,
        url: str,
        health_endpoint: str = "/health",
        **metadata: Any,
    ) -> None:
        self._services[name] = ServiceInfo(
            name=name,
            url=url,
            health_endpoint=health_endpoint,
            metadata=metadata,
        )

    def get(self, name: str) -> Optional[ServiceInfo]:
        return self._services.get(name)

    def all_services(self) -> list[ServiceInfo]:
        return list(self._services.values())

    async def check_health(self, name: str) -> ServiceInfo:
        """Check health of a single service."""
        svc = self._services.get(name)
        if not svc:
            raise ValueError(f"Unknown service: {name}")

        start = time.time()
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                resp = await client.get(f"{svc.url}{svc.health_endpoint}")
                elapsed = (time.time() - start) * 1000
                svc.response_time_ms = elapsed
                svc.status = ServiceStatus.HEALTHY if resp.status_code == 200 else ServiceStatus.UNHEALTHY
                svc.last_check = time.time()
                svc.metadata["last_response"] = resp.json() if resp.status_code == 200 else {}
        except Exception:
            svc.status = ServiceStatus.UNHEALTHY
            svc.response_time_ms = (time.time() - start) * 1000
            svc.last_check = time.time()

        return svc

    async def check_all(self) -> list[ServiceInfo]:
        """Check health of all registered services concurrently."""
        tasks = [self.check_health(name) for name in self._services]
        return await asyncio.gather(*tasks, return_exceptions=False)

    def summary(self) -> dict[str, Any]:
        """Get a summary of all service statuses."""
        healthy = sum(1 for s in self._services.values() if s.status == ServiceStatus.HEALTHY)
        total = len(self._services)
        return {
            "total_services": total,
            "healthy": healthy,
            "unhealthy": total - healthy,
            "services": {
                name: {
                    "status": svc.status.value,
                    "url": svc.url,
                    "response_time_ms": round(svc.response_time_ms, 1),
                }
                for name, svc in self._services.items()
            },
        }
