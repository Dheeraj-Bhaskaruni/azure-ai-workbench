"""Azure ML Model Registry integration for the serving pipeline."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

from azure.ai.ml import MLClient
from azure.ai.ml.entities import Model
from azure.identity import DefaultAzureCredential

logger = logging.getLogger(__name__)


class AzureMLModelSync:
    """Sync optimized models with Azure ML Model Registry."""

    def __init__(
        self,
        subscription_id: str,
        resource_group: str,
        workspace_name: str,
        credential: Optional[object] = None,
    ) -> None:
        self._credential = credential or DefaultAzureCredential()
        self._client = MLClient(
            credential=self._credential,
            subscription_id=subscription_id,
            resource_group_name=resource_group,
            workspace_name=workspace_name,
        )
        logger.info(
            "Azure ML sync initialized: %s/%s/%s",
            subscription_id, resource_group, workspace_name,
        )

    def register_optimized_model(
        self,
        name: str,
        version: str,
        local_path: str,
        optimization_method: str,
        base_model: str,
        metrics: Optional[dict[str, float]] = None,
        description: str = "",
    ) -> dict[str, Any]:
        """Register an optimized model in Azure ML.

        Args:
            name: Model name.
            version: Version string.
            local_path: Path to model artifacts.
            optimization_method: e.g. "gptq_4bit", "awq_4bit", "onnx_fp16".
            base_model: Original HuggingFace model name.
            metrics: Performance metrics (latency, throughput, etc.).
            description: Human-readable description.
        """
        tags = {
            "optimization_method": optimization_method,
            "base_model": base_model,
            "pipeline": "model-optimization-serving",
        }
        if metrics:
            tags.update({f"metric_{k}": str(v) for k, v in metrics.items()})

        model = Model(
            name=name,
            version=version,
            path=local_path if Path(local_path).exists() else None,
            description=description or f"{base_model} optimized with {optimization_method}",
            tags=tags,
        )

        registered = self._client.models.create_or_update(model)
        logger.info("Registered model %s v%s in Azure ML", name, version)
        return {
            "name": registered.name,
            "version": registered.version,
            "tags": dict(registered.tags) if registered.tags else {},
        }

    def get_model(self, name: str, version: Optional[str] = None) -> dict[str, Any]:
        """Get a model from registry."""
        if version:
            model = self._client.models.get(name=name, version=version)
        else:
            model = self._client.models.get(name=name, label="latest")
        return {
            "name": model.name,
            "version": model.version,
            "path": getattr(model, "path", None),
            "tags": dict(model.tags) if model.tags else {},
        }

    def download_model(self, name: str, version: str, output_dir: str) -> str:
        """Download model artifacts from Azure ML."""
        self._client.models.download(name=name, version=version, download_path=output_dir)
        logger.info("Downloaded %s v%s to %s", name, version, output_dir)
        return output_dir

    def list_models(self, name: Optional[str] = None) -> list[dict[str, Any]]:
        """List models in the registry."""
        if name:
            models = self._client.models.list(name=name)
        else:
            models = self._client.models.list()
        return [
            {
                "name": m.name,
                "version": m.version,
                "tags": dict(m.tags) if m.tags else {},
            }
            for m in models
        ]

    def compare_models(self, name: str) -> list[dict[str, Any]]:
        """Compare all versions of a model by their metrics."""
        versions = self.list_models(name=name)
        for v in versions:
            v["metrics"] = {
                k.replace("metric_", ""): float(val)
                for k, val in v.get("tags", {}).items()
                if k.startswith("metric_")
            }
        return sorted(
            versions,
            key=lambda x: x.get("metrics", {}).get("accuracy", 0),
            reverse=True,
        )
