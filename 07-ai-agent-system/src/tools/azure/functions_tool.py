"""Azure Functions invocation tool — triggers serverless functions via HTTP."""

from __future__ import annotations

import json
from typing import Any, Optional

import httpx

from src.tools.base import Tool, ToolResult


class AzureFunctionsTool(Tool):
    """Invoke an Azure Function by name with an optional JSON payload."""

    name = "azure_functions_invoke"
    description = (
        "Invoke an Azure Function by its route name. "
        "Useful for executing serverless compute jobs, data pipelines, or integrations."
    )
    parameters_schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "function_name": {
                "type": "string",
                "description": "The Azure Function route/name to invoke.",
            },
            "payload": {
                "type": "object",
                "description": "JSON payload to send as the request body.",
            },
            "method": {
                "type": "string",
                "enum": ["GET", "POST"],
                "description": "HTTP method (default: POST).",
            },
        },
        "required": ["function_name"],
    }

    def __init__(self, base_url: Optional[str] = None, function_key: Optional[str] = None) -> None:
        self._base_url = base_url
        self._function_key = function_key

    async def execute(  # type: ignore[override]
        self,
        function_name: str,
        payload: Optional[dict[str, Any]] = None,
        method: str = "POST",
        **_: Any,
    ) -> ToolResult:
        from src.config.settings import get_settings

        settings = get_settings()
        base_url = self._base_url or settings.azure_functions_base_url
        function_key = self._function_key or (
            settings.azure_functions_key.get_secret_value()
            if settings.azure_functions_key
            else None
        )

        if not base_url:
            return ToolResult.fail("Azure Functions base URL not configured.")

        url = f"{base_url.rstrip('/')}/{function_name}"
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if function_key:
            headers["x-functions-key"] = function_key

        try:
            async with httpx.AsyncClient(timeout=60.0) as client:
                if method.upper() == "GET":
                    resp = await client.get(url, headers=headers)
                else:
                    resp = await client.post(
                        url,
                        headers=headers,
                        content=json.dumps(payload or {}).encode(),
                    )
            try:
                body = resp.json()
            except Exception:  # noqa: BLE001
                body = resp.text

            if resp.is_success:
                return ToolResult.ok(body, function=function_name, status_code=resp.status_code)
            else:
                return ToolResult.fail(
                    f"Function returned {resp.status_code}: {body}",
                    function=function_name,
                )
        except Exception as exc:  # noqa: BLE001
            return ToolResult.fail(f"Azure Functions error: {exc}", function=function_name)
