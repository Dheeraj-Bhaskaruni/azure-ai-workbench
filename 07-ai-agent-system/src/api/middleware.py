"""FastAPI middleware: rate limiting, API key auth, request logging."""

from __future__ import annotations

import time
from collections import defaultdict
from typing import Optional

from fastapi import HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint

from src.config.logging_config import get_logger

logger = get_logger(__name__)


class RateLimitMiddleware(BaseHTTPMiddleware):
    """Simple in-memory sliding window rate limiter."""

    def __init__(self, app: object, max_requests: int = 60, window_seconds: int = 60) -> None:
        super().__init__(app)  # type: ignore[arg-type]
        self._max = max_requests
        self._window = window_seconds
        self._requests: dict[str, list[float]] = defaultdict(list)

    def _client_key(self, request: Request) -> str:
        fwd = request.headers.get("x-forwarded-for")
        if fwd:
            return fwd.split(",")[0].strip()
        return request.client.host if request.client else "unknown"

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        key = self._client_key(request)
        now = time.time()
        self._requests[key] = [t for t in self._requests[key] if t > now - self._window]
        if len(self._requests[key]) >= self._max:
            raise HTTPException(status_code=429, detail="Rate limit exceeded.")
        self._requests[key].append(now)
        response = await call_next(request)
        response.headers["X-RateLimit-Limit"] = str(self._max)
        response.headers["X-RateLimit-Remaining"] = str(self._max - len(self._requests[key]))
        return response


class APIKeyMiddleware(BaseHTTPMiddleware):
    """Optional API key authentication (disabled when api_key is None/empty)."""

    EXEMPT: set[str] = {"/health", "/docs", "/openapi.json", "/redoc", "/", "/ws"}

    def __init__(self, app: object, api_key: Optional[str] = None) -> None:
        super().__init__(app)  # type: ignore[arg-type]
        self._key = api_key

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        if not self._key:
            return await call_next(request)
        path = request.url.path
        if path in self.EXEMPT or path.startswith("/ws"):
            return await call_next(request)

        auth = request.headers.get("Authorization")
        hdr = request.headers.get("X-API-Key")
        provided: Optional[str] = None
        if auth and auth.startswith("Bearer "):
            provided = auth[7:]
        elif hdr:
            provided = hdr

        if provided != self._key:
            logger.warning("auth_failed", path=path)
            raise HTTPException(status_code=401, detail="Invalid or missing API key.")
        return await call_next(request)


class RequestLoggingMiddleware(BaseHTTPMiddleware):
    """Log every HTTP request with timing."""

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        start = time.time()
        response = await call_next(request)
        ms = round((time.time() - start) * 1000, 2)
        logger.info(
            "http_request",
            method=request.method,
            path=str(request.url.path),
            status=response.status_code,
            duration_ms=ms,
        )
        response.headers["X-Response-Time-Ms"] = str(ms)
        return response
