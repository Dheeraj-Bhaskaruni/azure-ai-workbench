"""HTTP request tool backed by httpx with timeout and size limits."""

from __future__ import annotations

import json
from typing import Any, Optional

import httpx

from src.tools.base import Tool, ToolResult

_MAX_RESPONSE_BYTES = 512 * 1024  # 512 KB
_DEFAULT_TIMEOUT = 30.0


class HttpRequestTool(Tool):
    """Make HTTP requests to external APIs or URLs."""

    name = "http_request"
    description = (
        "Make an HTTP request (GET, POST, PUT, DELETE, PATCH) to a URL "
        "and return the response status, headers, and body."
    )
    parameters_schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "url": {"type": "string", "description": "The full URL to request."},
            "method": {
                "type": "string",
                "enum": ["GET", "POST", "PUT", "DELETE", "PATCH"],
                "description": "HTTP method (default: GET).",
            },
            "headers": {
                "type": "object",
                "description": "Optional HTTP headers as a key-value object.",
            },
            "body": {
                "type": "string",
                "description": "Optional request body (JSON string or plain text).",
            },
            "timeout": {
                "type": "number",
                "description": f"Request timeout in seconds (default: {_DEFAULT_TIMEOUT}).",
            },
        },
        "required": ["url"],
    }

    async def execute(  # type: ignore[override]
        self,
        url: str,
        method: str = "GET",
        headers: Optional[dict[str, str]] = None,
        body: Optional[str] = None,
        timeout: float = _DEFAULT_TIMEOUT,
        **_: Any,
    ) -> ToolResult:
        headers = headers or {}
        timeout = min(float(timeout), 60.0)

        content: Optional[bytes] = body.encode() if body else None
        if content and "content-type" not in {k.lower() for k in headers}:
            # Auto-detect JSON
            try:
                json.loads(body)  # type: ignore[arg-type]
                headers["Content-Type"] = "application/json"
            except (json.JSONDecodeError, TypeError):
                headers["Content-Type"] = "text/plain"

        try:
            async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
                response = await client.request(
                    method=method.upper(),
                    url=url,
                    headers=headers,
                    content=content,
                )
            raw = response.content[:_MAX_RESPONSE_BYTES]
            try:
                body_parsed: Any = response.json()
            except Exception:  # noqa: BLE001
                body_parsed = raw.decode("utf-8", errors="replace")

            return ToolResult.ok(
                {
                    "status_code": response.status_code,
                    "headers": dict(response.headers),
                    "body": body_parsed,
                },
                url=url,
                method=method,
            )
        except httpx.TimeoutException:
            return ToolResult.fail(f"Request timed out after {timeout}s", url=url)
        except Exception as exc:  # noqa: BLE001
            return ToolResult.fail(f"HTTP error: {exc}", url=url)
