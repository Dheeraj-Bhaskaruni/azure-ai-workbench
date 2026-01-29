"""FastAPI middleware: rate limiting, API key authentication, and request logging."""

from __future__ import annotations

import time
from collections import defaultdict
from typing import Optional

from fastapi import HTTPException, Request, Response
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint

from src.config.logging_config import get_logger

logger = get_logger(__name__)


class RateLimitMiddleware(BaseHTTPMiddleware):
    """Simple in-memory sliding window rate limiter."""

    def __init__(
        self,
        app: object,
        max_requests: int = 60,
        window_seconds: int = 60,
    ) -> None:
        super().__init__(app)  # type: ignore[arg-type]
        self._max_requests = max_requests
        self._window = window_seconds
        self._requests: dict[str, list[float]] = defaultdict(list)

    def _get_client_key(self, request: Request) -> str:
        forwarded = request.headers.get("x-forwarded-for")
        if forwarded:
            return forwarded.split(",")[0].strip()
        return request.client.host if request.client else "unknown"

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        client_key = self._get_client_key(request)
        now = time.time()
        cutoff = now - self._window

        # Clean old entries
        self._requests[client_key] = [t for t in self._requests[client_key] if t > cutoff]

        if len(self._requests[client_key]) >= self._max_requests:
            logger.warning("rate_limit_exceeded", client=client_key)
            raise HTTPException(
                status_code=429,
                detail="Rate limit exceeded. Please try again later.",
            )

        self._requests[client_key].append(now)
        response = await call_next(request)
        response.headers["X-RateLimit-Limit"] = str(self._max_requests)
        response.headers["X-RateLimit-Remaining"] = str(
            self._max_requests - len(self._requests[client_key])
        )
        return response


class APIKeyMiddleware(BaseHTTPMiddleware):
    """API key authentication middleware.

    If api_key is None or empty, authentication is disabled (open access).
    """

    EXEMPT_PATHS: set[str] = {"/health", "/docs", "/openapi.json", "/redoc"}

    def __init__(self, app: object, api_key: Optional[str] = None) -> None:
        super().__init__(app)  # type: ignore[arg-type]
        self._api_key = api_key

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        if not self._api_key:
            return await call_next(request)

        if request.url.path in self.EXEMPT_PATHS:
            return await call_next(request)

        auth_header = request.headers.get("Authorization")
        api_key_header = request.headers.get("X-API-Key")

        provided_key: Optional[str] = None
        if auth_header and auth_header.startswith("Bearer "):
            provided_key = auth_header[7:]
        elif api_key_header:
            provided_key = api_key_header

        if provided_key != self._api_key:
            logger.warning("auth_failed", path=request.url.path)
            raise HTTPException(status_code=401, detail="Invalid or missing API key.")

        return await call_next(request)


class RequestLoggingMiddleware(BaseHTTPMiddleware):
    """Log every request with timing information."""

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        start = time.time()
        response = await call_next(request)
        duration_ms = (time.time() - start) * 1000

        logger.info(
            "http_request",
            method=request.method,
            path=str(request.url.path),
            status=response.status_code,
            duration_ms=round(duration_ms, 2),
            client=request.client.host if request.client else "unknown",
        )

        response.headers["X-Response-Time-Ms"] = str(round(duration_ms, 2))
        return response
