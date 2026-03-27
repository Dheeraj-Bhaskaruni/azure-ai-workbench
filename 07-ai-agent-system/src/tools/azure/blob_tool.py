"""Azure Blob Storage tool — read and write artifacts to a storage container."""

from __future__ import annotations

import base64
from typing import Any, Optional

from src.tools.base import Tool, ToolResult


class BlobStorageTool(Tool):
    """Read from and write to Azure Blob Storage.

    Uploaded content is stored as UTF-8 text. Binary uploads should be
    base64-encoded before passing to this tool.
    """

    name = "blob_storage"
    description = (
        "Upload or download files/artifacts to Azure Blob Storage. "
        "Use 'upload' to store generated code, reports, or data; "
        "'download' to retrieve previously stored content."
    )
    parameters_schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "operation": {
                "type": "string",
                "enum": ["upload", "download", "list", "delete"],
                "description": "The operation to perform.",
            },
            "blob_name": {
                "type": "string",
                "description": "The name/path of the blob in the container.",
            },
            "content": {
                "type": "string",
                "description": "Content to upload (required for 'upload' operation).",
            },
            "prefix": {
                "type": "string",
                "description": "Prefix filter for 'list' operation.",
            },
        },
        "required": ["operation"],
    }

    def __init__(self, blob_service_client: Optional[Any] = None) -> None:
        self._client = blob_service_client

    def _get_client(self) -> Any:
        if self._client is None:
            from src.azure_integration.blob_client import get_blob_service_client

            self._client = get_blob_service_client()
        return self._client

    async def execute(  # type: ignore[override]
        self,
        operation: str,
        blob_name: Optional[str] = None,
        content: Optional[str] = None,
        prefix: Optional[str] = None,
        **_: Any,
    ) -> ToolResult:
        from src.config.settings import get_settings

        settings = get_settings()
        container = settings.azure_storage_container

        try:
            client = self._get_client()
            container_client = client.get_container_client(container)

            if operation == "upload":
                if not blob_name or content is None:
                    return ToolResult.fail("'blob_name' and 'content' are required for upload.")
                blob_client = container_client.get_blob_client(blob_name)
                blob_client.upload_blob(content.encode("utf-8"), overwrite=True)
                return ToolResult.ok({"blob_name": blob_name, "size": len(content)})

            elif operation == "download":
                if not blob_name:
                    return ToolResult.fail("'blob_name' is required for download.")
                blob_client = container_client.get_blob_client(blob_name)
                data = blob_client.download_blob().readall().decode("utf-8")
                return ToolResult.ok({"blob_name": blob_name, "content": data})

            elif operation == "list":
                blobs = [b.name for b in container_client.list_blobs(name_starts_with=prefix)]
                return ToolResult.ok({"blobs": blobs, "count": len(blobs)})

            elif operation == "delete":
                if not blob_name:
                    return ToolResult.fail("'blob_name' is required for delete.")
                blob_client = container_client.get_blob_client(blob_name)
                blob_client.delete_blob()
                return ToolResult.ok({"deleted": blob_name})

            else:
                return ToolResult.fail(f"Unknown operation: {operation}")

        except Exception as exc:  # noqa: BLE001
            return ToolResult.fail(f"Blob storage error: {exc}", operation=operation)
