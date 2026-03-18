"""Web search tool — uses DuckDuckGo Instant Answer API (no API key required)."""

from __future__ import annotations

from typing import Any

import httpx

from src.tools.base import Tool, ToolResult

_DDGO_URL = "https://api.duckduckgo.com/"
_TIMEOUT = 15.0


class WebSearchTool(Tool):
    """Search the web using DuckDuckGo's Instant Answer API.

    Returns a summary, related topics, and any abstract text extracted from
    trusted sources. For richer results in production, swap the backend to
    Bing Search API or SerpAPI by replacing the ``_search`` implementation.
    """

    name = "web_search"
    description = (
        "Search the web for information on a query. "
        "Returns a summary, related topics, and key facts."
    )
    parameters_schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "The search query.",
            },
            "max_results": {
                "type": "integer",
                "description": "Maximum number of related results to return (default: 5).",
            },
        },
        "required": ["query"],
    }

    async def execute(self, query: str, max_results: int = 5, **_: Any) -> ToolResult:  # type: ignore[override]
        try:
            async with httpx.AsyncClient(timeout=_TIMEOUT) as client:
                resp = await client.get(
                    _DDGO_URL,
                    params={
                        "q": query,
                        "format": "json",
                        "no_redirect": "1",
                        "no_html": "1",
                    },
                )
            resp.raise_for_status()
            data = resp.json()

            results: list[dict[str, str]] = []

            # Abstract / instant answer
            if data.get("AbstractText"):
                results.append(
                    {
                        "title": data.get("Heading", query),
                        "snippet": data["AbstractText"],
                        "url": data.get("AbstractURL", ""),
                        "source": data.get("AbstractSource", "DuckDuckGo"),
                    }
                )

            # Related topics
            for topic in data.get("RelatedTopics", [])[:max_results]:
                if isinstance(topic, dict) and topic.get("Text"):
                    results.append(
                        {
                            "title": topic.get("Text", "")[:80],
                            "snippet": topic.get("Text", ""),
                            "url": topic.get("FirstURL", ""),
                            "source": "DuckDuckGo",
                        }
                    )

            if not results:
                return ToolResult.ok(
                    {"query": query, "results": [], "message": "No results found."},
                    query=query,
                )

            return ToolResult.ok(
                {"query": query, "results": results[:max_results]},
                query=query,
                result_count=len(results),
            )

        except httpx.HTTPStatusError as exc:
            return ToolResult.fail(f"Search API error {exc.response.status_code}", query=query)
        except Exception as exc:  # noqa: BLE001
            return ToolResult.fail(f"Search error: {exc}", query=query)
