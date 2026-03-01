"""Azure ML Model Registry for fine-tuned model versioning and deployment."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Optional

from azure.ai.ml import MLClient
from azure.ai.ml.entities import Model, ManagedOnlineDeployment, ManagedOnlineEndpoint
from azure.identity import DefaultAzureCredential

logger = logging.getLogger(__name__)


class AzureModelRegistry:
    """Register, version, and deploy fine-tuned models in Azure ML.

    Uses the mlops-workspace in ai-batch-rg.
    """

    def __init__(
        self,
        subscription_id: Optional[str] = None,
        resource_group: Optional[str] = None,
        workspace_name: Optional[str] = None,
        credential: Optional[object] = None,
    ) -> None:
        self._subscription_id = subscription_id or os.getenv("AZURE_ML_SUBSCRIPTION_ID")
        self._resource_group = resource_group or os.getenv("AZURE_ML_RESOURCE_GROUP", "ai-batch-rg")
        self._workspace_name = workspace_name or os.getenv("AZURE_ML_WORKSPACE_NAME", "mlops-workspace")
        self._credential = credential or DefaultAzureCredential()
        self._client: Optional[MLClient] = None

    @property
    def client(self) -> MLClient:
        if self._client is None:
            self._client = MLClient(
                credential=self._credential,
                subscription_id=self._subscription_id,
                resource_group_name=self._resource_group,
                workspace_name=self._workspace_name,
            )
        return self._client

    def register_model(
        self,
        name: str,
        model_path: str,
        version: Optional[str] = None,
        description: str = "",
        tags: Optional[dict[str, str]] = None,
        base_model: str = "",
        training_strategy: str = "",
        dataset: str = "",
    ) -> dict[str, Any]:
        """Register a fine-tuned model in Azure ML.

        Args:
            name: Model name (e.g., "tinyllama-qlora-alpaca").
            model_path: Path to model artifacts (merged weights directory).
            version: Version string. Auto-incremented if None.
            description: Human-readable description.
            tags: Additional tags.
            base_model: Original HuggingFace model name.
            training_strategy: e.g., "qlora", "lora", "full", "dpo".
            dataset: Training dataset used.
        """
        model_tags = {
            "pipeline": "llm-fine-tuning",
            "base_model": base_model,
            "training_strategy": training_strategy,
            "dataset": dataset,
        }
        if tags:
            model_tags.update(tags)

        model = Model(
            name=name,
            version=version,
            path=model_path if Path(model_path).exists() else None,
            description=description or f"{base_model} fine-tuned with {training_strategy} on {dataset}",
            tags=model_tags,
        )

        registered = self.client.models.create_or_update(model)
        logger.info("Registered model %s v%s in Azure ML", registered.name, registered.version)
        return {
            "name": registered.name,
            "version": registered.version,
            "tags": dict(registered.tags) if registered.tags else {},
        }

    def list_models(self, name: Optional[str] = None) -> list[dict[str, Any]]:
        """List models in the registry."""
        if name:
            models = self.client.models.list(name=name)
        else:
            models = self.client.models.list()
        return [
            {
                "name": m.name,
                "version": m.version,
                "tags": dict(m.tags) if m.tags else {},
                "description": m.description,
            }
            for m in models
        ]

    def get_model(self, name: str, version: Optional[str] = None) -> dict[str, Any]:
        """Get model details."""
        if version:
            model = self.client.models.get(name=name, version=version)
        else:
            model = self.client.models.get(name=name, label="latest")
        return {
            "name": model.name,
            "version": model.version,
            "path": getattr(model, "path", None),
            "tags": dict(model.tags) if model.tags else {},
            "description": model.description,
        }

    def download_model(self, name: str, version: str, output_dir: str = "./downloads") -> str:
        """Download model artifacts from Azure ML."""
        self.client.models.download(name=name, version=version, download_path=output_dir)
        logger.info("Downloaded %s v%s to %s", name, version, output_dir)
        return output_dir

    def deploy_to_endpoint(
        self,
        model_name: str,
        model_version: str,
        endpoint_name: str,
        instance_type: str = "Standard_DS3_v2",
        instance_count: int = 1,
    ) -> dict[str, Any]:
        """Deploy a fine-tuned model to a managed online endpoint.

        Args:
            model_name: Registered model name.
            model_version: Model version.
            endpoint_name: Name for the online endpoint.
            instance_type: Azure VM size.
            instance_count: Number of instances.
        """
        # Create endpoint
        endpoint = ManagedOnlineEndpoint(
            name=endpoint_name,
            description=f"Serving {model_name} v{model_version}",
        )
        self.client.online_endpoints.begin_create_or_update(endpoint).result()

        # Create deployment
        model_id = f"azureml:{model_name}:{model_version}"
        deployment = ManagedOnlineDeployment(
            name="default",
            endpoint_name=endpoint_name,
            model=model_id,
            instance_type=instance_type,
            instance_count=instance_count,
        )
        self.client.online_deployments.begin_create_or_update(deployment).result()

        # Get endpoint URI
        ep = self.client.online_endpoints.get(endpoint_name)
        logger.info("Model deployed to endpoint: %s", endpoint_name)
        return {
            "endpoint_name": endpoint_name,
            "model": f"{model_name}:{model_version}",
            "scoring_uri": ep.scoring_uri,
            "instance_type": instance_type,
            "instance_count": instance_count,
        }
