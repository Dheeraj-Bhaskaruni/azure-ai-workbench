"""Prometheus metrics for model serving observability."""

from __future__ import annotations

import logging
from typing import Optional

from prometheus_client import (
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    Info,
    generate_latest,
    make_asgi_app,
)

logger = logging.getLogger(__name__)

# Global registry
REGISTRY = CollectorRegistry()

# --- Request Metrics ---

REQUESTS_TOTAL = Counter(
    "model_serving_requests_total",
    "Total number of requests",
    ["endpoint", "method", "status"],
    registry=REGISTRY,
)

REQUEST_LATENCY = Histogram(
    "model_serving_request_duration_seconds",
    "Request latency in seconds",
    ["endpoint"],
    buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0),
    registry=REGISTRY,
)

REQUESTS_IN_PROGRESS = Gauge(
    "model_serving_requests_in_progress",
    "Number of requests currently being processed",
    ["endpoint"],
    registry=REGISTRY,
)

# --- Token Metrics ---

TOKENS_GENERATED = Counter(
    "model_serving_tokens_generated_total",
    "Total number of tokens generated",
    registry=REGISTRY,
)

TOKENS_INPUT = Counter(
    "model_serving_tokens_input_total",
    "Total number of input prompt tokens",
    registry=REGISTRY,
)

TOKEN_GENERATION_LATENCY = Histogram(
    "model_serving_token_generation_seconds",
    "Time per token generation in seconds",
    buckets=(0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5),
    registry=REGISTRY,
)

# --- Batch Metrics ---

BATCH_SIZE = Histogram(
    "model_serving_batch_size",
    "Inference batch sizes",
    buckets=(1, 2, 4, 8, 16, 32, 64),
    registry=REGISTRY,
)

BATCH_QUEUE_DEPTH = Gauge(
    "model_serving_batch_queue_depth",
    "Current batch queue depth",
    registry=REGISTRY,
)

# --- Model Metrics ---

MODEL_LOAD_TIME = Histogram(
    "model_serving_model_load_seconds",
    "Time to load the model in seconds",
    buckets=(1, 5, 10, 30, 60, 120, 300),
    registry=REGISTRY,
)

MODEL_INFO = Info(
    "model_serving_model",
    "Information about the loaded model",
    registry=REGISTRY,
)

# --- GPU Metrics ---

GPU_UTILIZATION = Gauge(
    "model_serving_gpu_utilization_percent",
    "GPU utilization percentage",
    ["device"],
    registry=REGISTRY,
)

GPU_MEMORY_USED = Gauge(
    "model_serving_gpu_memory_used_bytes",
    "GPU memory used in bytes",
    ["device"],
    registry=REGISTRY,
)

GPU_MEMORY_TOTAL = Gauge(
    "model_serving_gpu_memory_total_bytes",
    "GPU total memory in bytes",
    ["device"],
    registry=REGISTRY,
)

GPU_TEMPERATURE = Gauge(
    "model_serving_gpu_temperature_celsius",
    "GPU temperature in Celsius",
    ["device"],
    registry=REGISTRY,
)

# --- Error Metrics ---

ERRORS_TOTAL = Counter(
    "model_serving_errors_total",
    "Total number of errors",
    ["error_type"],
    registry=REGISTRY,
)

# --- Scaling Metrics ---

REPLICA_COUNT = Gauge(
    "model_serving_replica_count",
    "Current number of serving replicas",
    registry=REGISTRY,
)

ACTIVE_CONNECTIONS = Gauge(
    "model_serving_active_connections",
    "Number of active client connections",
    registry=REGISTRY,
)


def record_request(
    endpoint: str, method: str, status: int, duration: float
) -> None:
    """Record a completed request with all associated metrics.

    Args:
        endpoint: API endpoint path.
        method: HTTP method.
        status: HTTP status code.
        duration: Request duration in seconds.
    """
    REQUESTS_TOTAL.labels(
        endpoint=endpoint, method=method, status=str(status)
    ).inc()
    REQUEST_LATENCY.labels(endpoint=endpoint).observe(duration)


def record_generation(
    prompt_tokens: int,
    completion_tokens: int,
    duration: float,
) -> None:
    """Record token generation metrics.

    Args:
        prompt_tokens: Number of prompt tokens.
        completion_tokens: Number of generated tokens.
        duration: Total generation duration in seconds.
    """
    TOKENS_INPUT.inc(prompt_tokens)
    TOKENS_GENERATED.inc(completion_tokens)
    if completion_tokens > 0:
        TOKEN_GENERATION_LATENCY.observe(duration / completion_tokens)


def record_gpu_metrics(
    device_id: int,
    utilization: float,
    memory_used: float,
    memory_total: float,
    temperature: Optional[float] = None,
) -> None:
    """Record GPU metrics for a device.

    Args:
        device_id: GPU device index.
        utilization: GPU utilization as percentage (0-100).
        memory_used: GPU memory used in bytes.
        memory_total: GPU total memory in bytes.
        temperature: GPU temperature in Celsius.
    """
    device = str(device_id)
    GPU_UTILIZATION.labels(device=device).set(utilization)
    GPU_MEMORY_USED.labels(device=device).set(memory_used)
    GPU_MEMORY_TOTAL.labels(device=device).set(memory_total)
    if temperature is not None:
        GPU_TEMPERATURE.labels(device=device).set(temperature)


def set_model_info(
    model_name: str,
    backend: str,
    quantization: str = "none",
    dtype: str = "float16",
) -> None:
    """Set model information metric.

    Args:
        model_name: Model name or path.
        backend: Serving backend (pytorch, onnx, vllm).
        quantization: Quantization method applied.
        dtype: Model data type.
    """
    MODEL_INFO.info(
        {
            "model_name": model_name,
            "backend": backend,
            "quantization": quantization,
            "dtype": dtype,
        }
    )


def get_metrics() -> bytes:
    """Generate Prometheus metrics output.

    Returns:
        Bytes containing the Prometheus exposition format.
    """
    return generate_latest(REGISTRY)


def create_metrics_app():
    """Create an ASGI app for serving Prometheus metrics.

    Returns:
        ASGI application for the /metrics endpoint.
    """
    return make_asgi_app(REGISTRY)
