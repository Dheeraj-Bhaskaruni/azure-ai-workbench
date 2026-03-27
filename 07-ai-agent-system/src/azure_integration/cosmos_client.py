"""Azure Cosmos DB synchronous client factory."""

from __future__ import annotations

from azure.cosmos import CosmosClient

from src.config.settings import get_settings


def get_cosmos_client() -> CosmosClient:
    """Create and return a Cosmos DB client.

    Raises RuntimeError if Cosmos DB is not configured.
    """
    settings = get_settings()
    if not settings.cosmos_configured:
        raise RuntimeError(
            "Cosmos DB not configured. Set COSMOS_ENDPOINT and COSMOS_KEY."
        )
    return CosmosClient(
        url=settings.cosmos_endpoint,  # type: ignore[arg-type]
        credential=settings.cosmos_key.get_secret_value(),  # type: ignore[union-attr]
    )
