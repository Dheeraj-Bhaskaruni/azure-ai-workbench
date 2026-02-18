"""Azure ML Model Registry — register, version, list, and manage models."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from azure.ai.ml import MLClient
from azure.ai.ml.entities import Model
from azure.ai.ml.constants import AssetTypes

from src.config.logging_config import get_logger

logger = get_logger(__name__)


class AzureMLModelRegistry:
    """Wraps Azure ML Model Registry operations."""

    def __init__(self, ml_client: MLClient) -> None:
        self._client = ml_client

    def register_model(
        self,
        name: str,
        version: str,
        path: Optional[str] = None,
        description: str = "",
        model_type: str = "custom_model",
        tags: Optional[dict[str, str]] = None,
        properties: Optional[dict[str, str]] = None,
        flavors: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        """Register a model in Azure ML Model Registry."""
        model = Model(
            name=name,
            version=version,
            path=path,
            description=description,
            type=model_type,
            tags=tags or {},
            properties=properties or {},
        )
        registered = self._client.models.create_or_update(model)
        logger.info(
            "model_registered_azure_ml",
            name=registered.name,
            version=registered.version,
        )
        return self._model_to_dict(registered)

    def get_model(self, name: str, version: Optional[str] = None) -> dict[str, Any]:
        """Get a model by name and optionally version (latest if None)."""
        if version:
            model = self._client.models.get(name=name, version=version)
        else:
            model = self._client.models.get(name=name, label="latest")
        return self._model_to_dict(model)

    def list_models(self, name: Optional[str] = None) -> list[dict[str, Any]]:
        """List all models, or all versions of a specific model."""
        if name:
            models = self._client.models.list(name=name)
        else:
            models = self._client.models.list()
        result = [self._model_to_dict(m) for m in models]
        logger.info("listed_azure_ml_models", count=len(result), filter_name=name)
        return result

    def archive_model(self, name: str, version: str) -> bool:
        """Archive a model version."""
        try:
            self._client.models.archive(name=name, version=version)
            logger.info("model_archived", name=name, version=version)
            return True
        except Exception as e:
            logger.error("archive_model_failed", name=name, version=version, error=str(e))
            return False

    def download_model(self, name: str, version: str, download_path: str) -> str:
        """Download model files to local path."""
        model = self._client.models.get(name=name, version=version)
        if model.path:
            self._client.models.download(name=name, version=version, download_path=download_path)
            logger.info("model_downloaded", name=name, version=version, path=download_path)
        return download_path

    def sync_from_local_registry(
        self,
        local_model_name: str,
        local_version: str,
        local_artifact_path: str,
        metrics: Optional[dict[str, float]] = None,
        parameters: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        """Sync a model from the local SQLAlchemy registry to Azure ML."""
        tags = {}
        if metrics:
            tags.update({f"metric_{k}": str(v) for k, v in metrics.items()})
        if parameters:
            tags.update({f"param_{k}": str(v) for k, v in parameters.items()})

        return self.register_model(
            name=local_model_name,
            version=local_version,
            path=local_artifact_path if Path(local_artifact_path).exists() else None,
            description=f"Synced from local registry v{local_version}",
            tags=tags,
        )

    @staticmethod
    def _model_to_dict(model: Any) -> dict[str, Any]:
        """Convert Azure ML Model to plain dict."""
        return {
            "name": model.name,
            "version": model.version,
            "description": getattr(model, "description", ""),
            "path": getattr(model, "path", None),
            "type": getattr(model, "type", None),
            "tags": dict(model.tags) if model.tags else {},
            "properties": dict(model.properties) if model.properties else {},
            "creation_context": {
                "created_at": str(getattr(model.creation_context, "created_at", ""))
                if hasattr(model, "creation_context") and model.creation_context
                else None,
            },
        }
