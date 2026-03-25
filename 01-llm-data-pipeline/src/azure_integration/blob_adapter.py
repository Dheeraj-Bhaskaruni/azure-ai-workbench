"""Azure Blob Storage adapter — replaces MinIO for Azure deployments."""

from __future__ import annotations

import io
import json
import logging
from pathlib import Path
from typing import Any, Optional

from azure.identity import DefaultAzureCredential
from azure.storage.blob import BlobServiceClient

logger = logging.getLogger(__name__)


class AzureBlobDataStore:
    """Azure Blob Storage adapter for dataset and artifact storage."""

    def __init__(
        self,
        storage_account_url: str,
        container_name: str = "llm-pipeline-data",
        credential: Optional[object] = None,
    ) -> None:
        self._credential = credential or DefaultAzureCredential()
        self._service = BlobServiceClient(
            account_url=storage_account_url,
            credential=self._credential,
        )
        self._container_name = container_name
        self._ensure_container()

    def _ensure_container(self) -> None:
        try:
            self._service.create_container(self._container_name)
        except Exception:
            pass

    def upload_dataset(self, data: list[dict[str, Any]], dataset_name: str, version: str = "1") -> str:
        """Upload a dataset as JSONL to blob storage."""
        blob_name = f"datasets/{dataset_name}/v{version}/data.jsonl"
        content = "\n".join(json.dumps(row) for row in data)

        container = self._service.get_container_client(self._container_name)
        container.upload_blob(blob_name, content.encode(), overwrite=True)

        logger.info("Uploaded dataset %s v%s (%d rows)", dataset_name, version, len(data))
        return blob_name

    def download_dataset(self, dataset_name: str, version: str = "1") -> list[dict[str, Any]]:
        """Download a dataset from blob storage."""
        blob_name = f"datasets/{dataset_name}/v{version}/data.jsonl"
        container = self._service.get_container_client(self._container_name)
        blob = container.download_blob(blob_name)
        content = blob.readall().decode()

        rows = [json.loads(line) for line in content.strip().split("\n") if line]
        logger.info("Downloaded dataset %s v%s (%d rows)", dataset_name, version, len(rows))
        return rows

    def upload_file(self, local_path: str, blob_path: str) -> str:
        """Upload a local file to blob storage."""
        container = self._service.get_container_client(self._container_name)
        with open(local_path, "rb") as f:
            container.upload_blob(blob_path, f, overwrite=True)
        logger.info("Uploaded file %s → %s", local_path, blob_path)
        return blob_path

    def download_file(self, blob_path: str, local_path: str) -> str:
        """Download a file from blob storage to local."""
        container = self._service.get_container_client(self._container_name)
        blob = container.download_blob(blob_path)
        Path(local_path).parent.mkdir(parents=True, exist_ok=True)
        with open(local_path, "wb") as f:
            blob.readinto(f)
        return local_path

    def list_datasets(self) -> list[dict[str, str]]:
        """List available datasets."""
        container = self._service.get_container_client(self._container_name)
        datasets = {}
        for blob in container.list_blobs(name_starts_with="datasets/"):
            parts = blob.name.split("/")
            if len(parts) >= 3:
                key = f"{parts[1]}/{parts[2]}"
                if key not in datasets:
                    datasets[key] = {
                        "name": parts[1],
                        "version": parts[2].lstrip("v"),
                        "blob_prefix": f"datasets/{parts[1]}/{parts[2]}",
                    }
        return list(datasets.values())

    def upload_evaluation_report(
        self, report: dict[str, Any], eval_name: str, timestamp: str
    ) -> str:
        """Upload an evaluation report as JSON."""
        blob_name = f"evaluations/{eval_name}/{timestamp}/report.json"
        content = json.dumps(report, indent=2, default=str)
        container = self._service.get_container_client(self._container_name)
        container.upload_blob(blob_name, content.encode(), overwrite=True)
        logger.info("Uploaded eval report: %s", blob_name)
        return blob_name
