"""Azure Blob Storage client factory."""

from __future__ import annotations

from azure.storage.blob import BlobServiceClient

from src.config.settings import get_settings


def get_blob_service_client() -> BlobServiceClient:
    """Create and return an Azure Blob Service client.

    Raises RuntimeError if storage is not configured.
    """
    settings = get_settings()
    if not settings.azure_storage_connection_string:
        raise RuntimeError(
            "Azure Blob Storage not configured. Set AZURE_STORAGE_CONNECTION_STRING."
        )
    return BlobServiceClient.from_connection_string(
        settings.azure_storage_connection_string.get_secret_value()
    )
