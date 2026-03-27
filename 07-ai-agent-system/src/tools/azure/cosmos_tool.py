"""Cosmos DB query tool — runs SQL queries against a Cosmos container."""

from __future__ import annotations

from typing import Any, Optional

from src.tools.base import Tool, ToolResult


class CosmosQueryTool(Tool):
    """Execute a SQL query against an Azure Cosmos DB container."""

    name = "cosmos_db_query"
    description = (
        "Run a SQL-like query against Azure Cosmos DB and return matching documents. "
        "Useful for retrieving structured data, memory entries, or task history."
    )
    parameters_schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Cosmos DB SQL query, e.g. 'SELECT * FROM c WHERE c.type = \"task\"'.",
            },
            "container": {
                "type": "string",
                "description": "Target container name. Defaults to the episodic memory container.",
            },
            "max_items": {
                "type": "integer",
                "description": "Maximum items to return (default: 20).",
            },
        },
        "required": ["query"],
    }

    def __init__(self, cosmos_client: Optional[Any] = None) -> None:
        self._cosmos_client = cosmos_client

    async def execute(  # type: ignore[override]
        self,
        query: str,
        container: Optional[str] = None,
        max_items: int = 20,
        **_: Any,
    ) -> ToolResult:
        if self._cosmos_client is None:
            try:
                from src.azure_integration.cosmos_client import get_cosmos_client

                self._cosmos_client = get_cosmos_client()
            except Exception as exc:  # noqa: BLE001
                return ToolResult.fail(f"Cosmos DB not configured: {exc}")

        from src.config.settings import get_settings

        settings = get_settings()
        container_name = container or settings.cosmos_episodic_container

        try:
            db = self._cosmos_client.get_database_client(settings.cosmos_database)
            ctr = db.get_container_client(container_name)
            items = list(ctr.query_items(query=query, enable_cross_partition_query=True))
            return ToolResult.ok(
                items[:max_items],
                container=container_name,
                total_returned=len(items[:max_items]),
            )
        except Exception as exc:  # noqa: BLE001
            return ToolResult.fail(f"Cosmos query error: {exc}", query=query)
