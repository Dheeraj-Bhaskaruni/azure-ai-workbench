"""Base classes and data models for quantization."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import torch


@dataclass
class BenchmarkResult:
    """Results from benchmarking a model."""

    latency_p50_ms: float
    latency_p95_ms: float
    latency_p99_ms: float
    latency_mean_ms: float
    throughput_tokens_per_sec: float
    memory_peak_mb: float
    memory_allocated_mb: float
    num_samples: int
    total_tokens_generated: int
    model_size_mb: float
    extra: dict[str, Any] = field(default_factory=dict)

    def summary(self) -> str:
        """Return a human-readable summary."""
        return (
            f"Latency: p50={self.latency_p50_ms:.1f}ms, "
            f"p95={self.latency_p95_ms:.1f}ms, "
            f"p99={self.latency_p99_ms:.1f}ms | "
            f"Throughput: {self.throughput_tokens_per_sec:.1f} tok/s | "
            f"Memory: {self.memory_peak_mb:.0f}MB peak | "
            f"Model size: {self.model_size_mb:.0f}MB"
        )


@dataclass
class QuantizationResult:
    """Result of a quantization operation."""

    method: str
    bits: int
    original_size_mb: float
    quantized_size_mb: float
    compression_ratio: float
    output_path: Path
    duration_seconds: float
    benchmark: Optional[BenchmarkResult] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def size_reduction_pct(self) -> float:
        """Percentage reduction in model size."""
        if self.original_size_mb == 0:
            return 0.0
        return (1 - self.quantized_size_mb / self.original_size_mb) * 100


class BaseQuantizer(ABC):
    """Abstract base class for all quantizers."""

    def __init__(
        self,
        model_name_or_path: str,
        output_dir: Path,
        bits: int = 4,
        group_size: int = 128,
        device: str = "auto",
    ) -> None:
        self.model_name_or_path = model_name_or_path
        self.output_dir = Path(output_dir)
        self.bits = bits
        self.group_size = group_size
        self.device = device
        self.output_dir.mkdir(parents=True, exist_ok=True)

    @abstractmethod
    def quantize(
        self,
        calibration_data: Optional[list[str]] = None,
        **kwargs: Any,
    ) -> QuantizationResult:
        """Quantize the model.

        Args:
            calibration_data: Optional calibration text samples.
            **kwargs: Additional quantization parameters.

        Returns:
            QuantizationResult with details of the quantization.
        """
        ...

    @abstractmethod
    def load_quantized(self, path: Optional[Path] = None) -> Any:
        """Load a previously quantized model.

        Args:
            path: Path to the quantized model. Uses default output if None.

        Returns:
            The loaded quantized model.
        """
        ...

    def _get_model_size_mb(self, path: Path) -> float:
        """Calculate the total size of model files in MB."""
        total_size = 0
        if path.is_file():
            total_size = path.stat().st_size
        elif path.is_dir():
            for f in path.rglob("*"):
                if f.is_file():
                    total_size += f.stat().st_size
        return total_size / (1024 * 1024)

    def _get_device(self) -> torch.device:
        """Resolve the target device."""
        if self.device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(self.device)

    def _timed_context(self) -> _TimedContext:
        """Return a context manager that records elapsed time."""
        return _TimedContext()


class _TimedContext:
    """Simple context manager to measure elapsed time."""

    def __init__(self) -> None:
        self.start_time: float = 0.0
        self.elapsed: float = 0.0

    def __enter__(self) -> _TimedContext:
        self.start_time = time.perf_counter()
        return self

    def __exit__(self, *args: Any) -> None:
        self.elapsed = time.perf_counter() - self.start_time
