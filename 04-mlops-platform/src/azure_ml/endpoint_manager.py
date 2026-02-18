"""Azure ML Managed Endpoint deployment and management."""

from __future__ import annotations

from typing import Any, Optional

from azure.ai.ml import MLClient
from azure.ai.ml.entities import (
    ManagedOnlineDeployment,
    ManagedOnlineEndpoint,
    Model,
    Environment,
    CodeConfiguration,
)

from src.config.logging_config import get_logger

logger = get_logger(__name__)


class AzureMLEndpointManager:
    """Manages Azure ML Managed Online Endpoints for model serving."""

    def __init__(self, ml_client: MLClient) -> None:
        self._client = ml_client

    def create_endpoint(
        self,
        name: str,
        description: str = "",
        auth_mode: str = "key",
        tags: Optional[dict[str, str]] = None,
    ) -> dict[str, Any]:
        """Create a managed online endpoint."""
        endpoint = ManagedOnlineEndpoint(
            name=name,
            description=description,
            auth_mode=auth_mode,
            tags=tags or {},
        )
        result = self._client.online_endpoints.begin_create_or_update(endpoint).result()
        logger.info("endpoint_created", name=name, scoring_uri=result.scoring_uri)
        return self._endpoint_to_dict(result)

    def create_deployment(
        self,
        endpoint_name: str,
        deployment_name: str,
        model_name: str,
        model_version: str,
        instance_type: str = "Standard_DS2_v2",
        instance_count: int = 1,
        scoring_script: Optional[str] = None,
        environment_name: Optional[str] = None,
        environment_version: Optional[str] = None,
    ) -> dict[str, Any]:
        """Deploy a model version to a managed endpoint."""
        model_id = f"azureml:{model_name}:{model_version}"

        deployment = ManagedOnlineDeployment(
            name=deployment_name,
            endpoint_name=endpoint_name,
            model=model_id,
            instance_type=instance_type,
            instance_count=instance_count,
        )

        if scoring_script and environment_name:
            deployment.code_configuration = CodeConfiguration(scoring_script=scoring_script)
            deployment.environment = f"azureml:{environment_name}:{environment_version or 'latest'}"

        result = self._client.online_deployments.begin_create_or_update(deployment).result()
        logger.info(
            "deployment_created",
            endpoint=endpoint_name,
            deployment=deployment_name,
            model=model_id,
            instance_type=instance_type,
        )
        return {
            "name": result.name,
            "endpoint_name": endpoint_name,
            "model": model_id,
            "instance_type": instance_type,
            "instance_count": instance_count,
            "provisioning_state": getattr(result, "provisioning_state", None),
        }

    def update_traffic(
        self,
        endpoint_name: str,
        traffic: dict[str, int],
    ) -> dict[str, Any]:
        """Update traffic allocation across deployments (for blue/green, canary)."""
        endpoint = self._client.online_endpoints.get(endpoint_name)
        endpoint.traffic = traffic
        result = self._client.online_endpoints.begin_create_or_update(endpoint).result()
        logger.info("traffic_updated", endpoint=endpoint_name, traffic=traffic)
        return self._endpoint_to_dict(result)

    def invoke_endpoint(
        self,
        endpoint_name: str,
        request_payload: dict[str, Any],
        deployment_name: Optional[str] = None,
    ) -> Any:
        """Send an inference request to an endpoint."""
        import json
        import tempfile
        from pathlib import Path

        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(request_payload, f)
            temp_path = f.name

        result = self._client.online_endpoints.invoke(
            endpoint_name=endpoint_name,
            request_file=temp_path,
            deployment_name=deployment_name,
        )
        Path(temp_path).unlink(missing_ok=True)
        logger.info("endpoint_invoked", endpoint=endpoint_name, deployment=deployment_name)
        return json.loads(result) if isinstance(result, str) else result

    def list_endpoints(self) -> list[dict[str, Any]]:
        """List all managed online endpoints."""
        endpoints = self._client.online_endpoints.list()
        return [self._endpoint_to_dict(ep) for ep in endpoints]

    def get_endpoint(self, name: str) -> dict[str, Any]:
        """Get endpoint details."""
        ep = self._client.online_endpoints.get(name)
        return self._endpoint_to_dict(ep)

    def list_deployments(self, endpoint_name: str) -> list[dict[str, Any]]:
        """List all deployments for an endpoint."""
        deps = self._client.online_deployments.list(endpoint_name=endpoint_name)
        results = []
        for d in deps:
            results.append({
                "name": d.name,
                "endpoint_name": endpoint_name,
                "model": getattr(d, "model", None),
                "instance_type": getattr(d, "instance_type", None),
                "instance_count": getattr(d, "instance_count", None),
                "provisioning_state": getattr(d, "provisioning_state", None),
            })
        return results

    def delete_deployment(self, endpoint_name: str, deployment_name: str) -> bool:
        """Delete a deployment from an endpoint."""
        try:
            self._client.online_deployments.begin_delete(
                name=deployment_name,
                endpoint_name=endpoint_name,
            ).result()
            logger.info("deployment_deleted", endpoint=endpoint_name, deployment=deployment_name)
            return True
        except Exception as e:
            logger.error("delete_deployment_failed", error=str(e))
            return False

    def delete_endpoint(self, name: str) -> bool:
        """Delete an endpoint and all its deployments."""
        try:
            self._client.online_endpoints.begin_delete(name=name).result()
            logger.info("endpoint_deleted", name=name)
            return True
        except Exception as e:
            logger.error("delete_endpoint_failed", error=str(e))
            return False

    def get_logs(self, endpoint_name: str, deployment_name: str, lines: int = 100) -> str:
        """Fetch inference logs from a deployment."""
        return self._client.online_deployments.get_logs(
            name=deployment_name,
            endpoint_name=endpoint_name,
            lines=lines,
        )

    @staticmethod
    def _endpoint_to_dict(endpoint: Any) -> dict[str, Any]:
        return {
            "name": endpoint.name,
            "scoring_uri": getattr(endpoint, "scoring_uri", None),
            "swagger_uri": getattr(endpoint, "swagger_uri", None),
            "auth_mode": getattr(endpoint, "auth_mode", None),
            "traffic": dict(endpoint.traffic) if endpoint.traffic else {},
            "provisioning_state": getattr(endpoint, "provisioning_state", None),
            "tags": dict(endpoint.tags) if endpoint.tags else {},
        }
