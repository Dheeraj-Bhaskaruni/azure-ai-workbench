"""Liveness, readiness, and GPU health reporting."""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)


@dataclass
class GPUInfo:
    """GPU device information and utilization."""

    device_id: int
    name: str
    total_memory_mb: float
    used_memory_mb: float
    free_memory_mb: float
    utilization_pct: float
    temperature_c: Optional[float] = None

    @property
    def memory_utilization(self) -> float:
        """Memory utilization as a fraction."""
        if self.total_memory_mb == 0:
            return 0.0
        return self.used_memory_mb / self.total_memory_mb


@dataclass
class HealthStatus:
    """Complete health status report."""

    alive: bool
    ready: bool
    model_loaded: bool
    uptime_seconds: float
    gpu_info: list[GPUInfo] = field(default_factory=list)
    error: Optional[str] = None
    checks: dict[str, bool] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)


class HealthChecker:
    """Performs liveness, readiness, and GPU health checks.

    Designed for Kubernetes probes with configurable check intervals
    and failure thresholds.
    """

    def __init__(
        self,
        check_interval_s: int = 10,
        failure_threshold: int = 3,
        success_threshold: int = 1,
    ) -> None:
        self.check_interval_s = check_interval_s
        self.failure_threshold = failure_threshold
        self.success_threshold = success_threshold
        self._start_time = time.time()
        self._model_loaded = False
        self._consecutive_failures = 0
        self._consecutive_successes = 0
        self._last_status: Optional[HealthStatus] = None
        self._custom_checks: dict[str, Callable[[], bool]] = {}
        self._running = False
        self._task: Optional[asyncio.Task[None]] = None

    def register_check(self, name: str, check_fn: Callable[[], bool]) -> None:
        """Register a custom health check function.

        Args:
            name: Check name.
            check_fn: Callable returning True if healthy.
        """
        self._custom_checks[name] = check_fn

    def set_model_loaded(self, loaded: bool) -> None:
        """Update model loaded status."""
        self._model_loaded = loaded

    async def start(self) -> None:
        """Start periodic health checks."""
        self._running = True
        self._task = asyncio.create_task(self._check_loop())
        logger.info("Health checker started (interval=%ds)", self.check_interval_s)

    async def stop(self) -> None:
        """Stop periodic health checks."""
        self._running = False
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass

    async def _check_loop(self) -> None:
        """Periodic health check loop."""
        while self._running:
            try:
                status = self.check_health()
                self._last_status = status

                if status.ready:
                    self._consecutive_successes += 1
                    self._consecutive_failures = 0
                else:
                    self._consecutive_failures += 1
                    self._consecutive_successes = 0

                if self._consecutive_failures >= self.failure_threshold:
                    logger.error(
                        "Health check failed %d consecutive times",
                        self._consecutive_failures,
                    )
            except Exception as e:
                logger.error("Health check error: %s", e)
                self._consecutive_failures += 1

            await asyncio.sleep(self.check_interval_s)

    def check_liveness(self) -> bool:
        """Liveness probe: is the process alive and responding?

        Returns:
            True if the service is alive.
        """
        return True

    def check_readiness(self) -> bool:
        """Readiness probe: is the service ready to accept traffic?

        Returns:
            True if model is loaded and all checks pass.
        """
        if not self._model_loaded:
            return False

        for name, check_fn in self._custom_checks.items():
            try:
                if not check_fn():
                    logger.warning("Readiness check '%s' failed", name)
                    return False
            except Exception as e:
                logger.warning("Readiness check '%s' raised error: %s", name, e)
                return False

        return True

    def check_health(self) -> HealthStatus:
        """Full health check including GPU status.

        Returns:
            Complete HealthStatus report.
        """
        alive = self.check_liveness()
        ready = self.check_readiness()
        gpu_info = self._get_gpu_info()

        check_results: dict[str, bool] = {}
        for name, check_fn in self._custom_checks.items():
            try:
                check_results[name] = check_fn()
            except Exception:
                check_results[name] = False

        return HealthStatus(
            alive=alive,
            ready=ready,
            model_loaded=self._model_loaded,
            uptime_seconds=time.time() - self._start_time,
            gpu_info=gpu_info,
            checks=check_results,
        )

    def _get_gpu_info(self) -> list[GPUInfo]:
        """Collect GPU information using PyTorch CUDA APIs.

        Returns:
            List of GPUInfo for each available GPU.
        """
        gpu_list: list[GPUInfo] = []

        try:
            import torch

            if not torch.cuda.is_available():
                return gpu_list

            for i in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(i)
                total_mem = props.total_mem / (1024 * 1024)
                allocated = torch.cuda.memory_allocated(i) / (1024 * 1024)
                free_mem = total_mem - allocated

                # Try to get utilization via nvidia-smi
                utilization = 0.0
                temperature = None
                try:
                    import subprocess

                    result = subprocess.run(
                        [
                            "nvidia-smi",
                            f"--id={i}",
                            "--query-gpu=utilization.gpu,temperature.gpu",
                            "--format=csv,noheader,nounits",
                        ],
                        capture_output=True,
                        text=True,
                        timeout=5,
                    )
                    if result.returncode == 0:
                        parts = result.stdout.strip().split(",")
                        utilization = float(parts[0].strip())
                        temperature = float(parts[1].strip())
                except (FileNotFoundError, subprocess.TimeoutExpired, ValueError):
                    pass

                gpu_list.append(
                    GPUInfo(
                        device_id=i,
                        name=props.name,
                        total_memory_mb=total_mem,
                        used_memory_mb=allocated,
                        free_memory_mb=free_mem,
                        utilization_pct=utilization,
                        temperature_c=temperature,
                    )
                )
        except ImportError:
            pass

        return gpu_list

    def get_report(self) -> dict[str, Any]:
        """Generate a human-readable health report.

        Returns:
            Dict with health information suitable for API responses.
        """
        status = self.check_health()
        report: dict[str, Any] = {
            "alive": status.alive,
            "ready": status.ready,
            "model_loaded": status.model_loaded,
            "uptime_seconds": round(status.uptime_seconds, 1),
            "consecutive_failures": self._consecutive_failures,
            "checks": status.checks,
        }

        if status.gpu_info:
            report["gpus"] = [
                {
                    "id": gpu.device_id,
                    "name": gpu.name,
                    "memory_used_mb": round(gpu.used_memory_mb, 1),
                    "memory_total_mb": round(gpu.total_memory_mb, 1),
                    "utilization_pct": gpu.utilization_pct,
                    "temperature_c": gpu.temperature_c,
                }
                for gpu in status.gpu_info
            ]

        return report
