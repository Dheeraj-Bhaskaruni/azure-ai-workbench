"""Azure Blob Storage client for model artifact management."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Optional

from azure.identity import DefaultAzureCredential
from azure.storage.blob import BlobServiceClient, ContainerClient

logger = logging.getLogger(__name__)


class AzureBlobModelStore:
    """Upload / download model artifacts to Azure Blob Storage."""

    def __init__(
        self,
        storage_account_url: str,
        container_name: str = "model-artifacts",
        credential: Optional[object] = None,
    ) -> None:
        self._credential = credential or DefaultAzureCredential()
        self._blob_service = BlobServiceClient(
            account_url=storage_account_url,
            credential=self._credential,
        )
        self._container_name = container_name
        self._ensure_container()

    def _ensure_container(self) -> None:
        try:
            self._blob_service.create_container(self._container_name)
            logger.info("Created container %s", self._container_name)
        except Exception:
            pass  # already exists

    @property
    def container(self) -> ContainerClient:
        return self._blob_service.get_container_client(self._container_name)

    def upload_model(self, local_dir: str, model_name: str, version: str) -> str:
        """Upload all files in a directory as a model artifact."""
        prefix = f"{model_name}/{version}"
        local_path = Path(local_dir)

        uploaded = 0
        for file_path in local_path.rglob("*"):
            if file_path.is_file():
                blob_name = f"{prefix}/{file_path.relative_to(local_path)}"
                blob_client = self.container.get_blob_client(blob_name)
                with open(file_path, "rb") as f:
                    blob_client.upload_blob(f, overwrite=True)
                uploaded += 1

        logger.info("Uploaded %d files to %s/%s", uploaded, self._container_name, prefix)
        return prefix

    def download_model(self, model_name: str, version: str, output_dir: str) -> str:
        """Download a model artifact to local directory."""
        prefix = f"{model_name}/{version}"
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        downloaded = 0
        for blob in self.container.list_blobs(name_starts_with=prefix):
            relative = blob.name[len(prefix) :].lstrip("/")
            local_file = output_path / relative
            local_file.parent.mkdir(parents=True, exist_ok=True)

            blob_client = self.container.get_blob_client(blob.name)
            with open(local_file, "wb") as f:
                data = blob_client.download_blob()
                data.readinto(f)
            downloaded += 1

        logger.info("Downloaded %d files from %s to %s", downloaded, prefix, output_dir)
        return output_dir

    def list_models(self) -> list[dict[str, str]]:
        """List all model artifacts by prefix."""
        models = {}
        for blob in self.container.list_blobs():
            parts = blob.name.split("/")
            if len(parts) >= 2:
                key = f"{parts[0]}/{parts[1]}"
                if key not in models:
                    models[key] = {
                        "model_name": parts[0],
                        "version": parts[1],
                        "blob_prefix": key,
                    }
        return list(models.values())

    def delete_model(self, model_name: str, version: str) -> int:
        """Delete all blobs for a model version."""
        prefix = f"{model_name}/{version}"
        deleted = 0
        for blob in self.container.list_blobs(name_starts_with=prefix):
            self.container.delete_blob(blob.name)
            deleted += 1
        logger.info("Deleted %d blobs for %s", deleted, prefix)
        return deleted
