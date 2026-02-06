"""Structured request/response logging for observability."""

from __future__ import annotations

import logging
import time
import uuid
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field
from typing import Any, Optional

import structlog

logger = structlog.get_logger(__name__)

_request_id_var: ContextVar[str] = ContextVar("request_id", default="")


@dataclass
class RequestLog:
    """Structured log entry for an API request."""

    request_id: str
    timestamp: float
    method: str
    endpoint: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_ms: float = 0.0
    status_code: int = 200
    error: Optional[str] = None
    client_ip: Optional[str] = None
    user_agent: Optional[str] = None
    stream: bool = False
    temperature: float = 0.7
    max_tokens: Optional[int] = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dict, excluding None values."""
        d = asdict(self)
        return {k: v for k, v in d.items() if v is not None}


class RequestLogger:
    """Structured logger for request/response lifecycle events."""

    def __init__(self, service_name: str = "model-serving") -> None:
        self.service_name = service_name
        self._log = structlog.get_logger(service_name)

    def log_request_start(
        self,
        method: str,
        endpoint: str,
        client_ip: Optional[str] = None,
        request_id: Optional[str] = None,
        **extra: Any,
    ) -> str:
        """Log the start of a request.

        Args:
            method: HTTP method.
            endpoint: API endpoint.
            client_ip: Client IP address.
            request_id: Optional request ID (generated if not provided).
            **extra: Additional context.

        Returns:
            The request ID.
        """
        if request_id is None:
            request_id = f"req-{uuid.uuid4().hex[:12]}"

        _request_id_var.set(request_id)

        self._log.info(
            "request_started",
            request_id=request_id,
            method=method,
            endpoint=endpoint,
            client_ip=client_ip,
            **extra,
        )

        return request_id

    def log_request_end(
        self,
        request_log: RequestLog,
    ) -> None:
        """Log the completion of a request.

        Args:
            request_log: Complete request log entry.
        """
        log_data = request_log.to_dict()
        log_method = self._log.info if request_log.status_code < 400 else self._log.error

        log_method(
            "request_completed",
            **log_data,
        )

    def log_generation(
        self,
        request_id: str,
        prompt_tokens: int,
        completion_tokens: int,
        latency_ms: float,
        model: str,
        stream: bool = False,
    ) -> None:
        """Log a generation event with token metrics.

        Args:
            request_id: Request identifier.
            prompt_tokens: Number of input tokens.
            completion_tokens: Number of generated tokens.
            latency_ms: Generation latency in milliseconds.
            model: Model identifier.
            stream: Whether this was a streaming request.
        """
        tokens_per_second = (
            completion_tokens / (latency_ms / 1000)
            if latency_ms > 0
            else 0.0
        )

        self._log.info(
            "generation_completed",
            request_id=request_id,
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            latency_ms=round(latency_ms, 2),
            tokens_per_second=round(tokens_per_second, 1),
            stream=stream,
        )

    def log_error(
        self,
        request_id: str,
        error: Exception,
        endpoint: str = "",
        **extra: Any,
    ) -> None:
        """Log an error event.

        Args:
            request_id: Request identifier.
            error: The exception that occurred.
            endpoint: API endpoint where error occurred.
            **extra: Additional context.
        """
        self._log.error(
            "request_error",
            request_id=request_id,
            error_type=type(error).__name__,
            error_message=str(error),
            endpoint=endpoint,
            **extra,
        )

    def log_model_loaded(
        self,
        model_name: str,
        backend: str,
        load_time_s: float,
        **extra: Any,
    ) -> None:
        """Log model loading event.

        Args:
            model_name: Model name or path.
            backend: Serving backend used.
            load_time_s: Time to load model in seconds.
            **extra: Additional context.
        """
        self._log.info(
            "model_loaded",
            model_name=model_name,
            backend=backend,
            load_time_seconds=round(load_time_s, 2),
            **extra,
        )

    def log_batch(
        self,
        batch_size: int,
        latency_ms: float,
        total_tokens: int,
    ) -> None:
        """Log a batch processing event.

        Args:
            batch_size: Number of requests in the batch.
            latency_ms: Batch processing latency.
            total_tokens: Total tokens generated in the batch.
        """
        self._log.info(
            "batch_processed",
            batch_size=batch_size,
            latency_ms=round(latency_ms, 2),
            total_tokens=total_tokens,
        )


def get_request_id() -> str:
    """Get the current request ID from context.

    Returns:
        Current request ID or empty string.
    """
    return _request_id_var.get()
