"""Deploy serving containers to Azure Container Instances."""

from __future__ import annotations

import logging
from typing import Any, Optional

from azure.identity import DefaultAzureCredential
from azure.mgmt.containerinstance import ContainerInstanceManagementClient
from azure.mgmt.containerinstance.models import (
    Container,
    ContainerGroup,
    ContainerPort,
    EnvironmentVariable,
    IpAddress,
    OperatingSystemTypes,
    Port,
    ResourceRequests,
    ResourceRequirements,
)

logger = logging.getLogger(__name__)


class AzureContainerDeployer:
    """Deploy model serving containers to Azure Container Instances (ACI)."""

    def __init__(
        self,
        subscription_id: str,
        resource_group: str,
        credential: Optional[object] = None,
    ) -> None:
        self._credential = credential or DefaultAzureCredential()
        self._subscription_id = subscription_id
        self._resource_group = resource_group
        self._client = ContainerInstanceManagementClient(
            credential=self._credential,
            subscription_id=subscription_id,
        )

    def deploy(
        self,
        name: str,
        image: str,
        port: int = 8000,
        cpu: float = 2.0,
        memory_gb: float = 4.0,
        env_vars: Optional[dict[str, str]] = None,
        gpu_count: int = 0,
        location: str = "southcentralus",
    ) -> dict[str, Any]:
        """Deploy a container group to ACI.

        Args:
            name: Container group name.
            image: Docker image (e.g., myregistry.azurecr.io/model-server:latest).
            port: Port to expose.
            cpu: CPU cores.
            memory_gb: Memory in GB.
            env_vars: Environment variables.
            gpu_count: Number of GPUs (0 for CPU only).
            location: Azure region.

        Returns:
            Deployment info dict.
        """
        environment = [
            EnvironmentVariable(name=k, value=v)
            for k, v in (env_vars or {}).items()
        ]

        resource_requests = ResourceRequests(cpu=cpu, memory_in_gb=memory_gb)
        if gpu_count > 0:
            from azure.mgmt.containerinstance.models import GpuResource
            resource_requests.gpu = GpuResource(count=gpu_count, sku="V100")

        container = Container(
            name=name,
            image=image,
            resources=ResourceRequirements(requests=resource_requests),
            ports=[ContainerPort(port=port)],
            environment_variables=environment,
        )

        group = ContainerGroup(
            location=location,
            containers=[container],
            os_type=OperatingSystemTypes.LINUX,
            ip_address=IpAddress(
                type="Public",
                ports=[Port(port=port, protocol="TCP")],
            ),
            restart_policy="OnFailure",
        )

        result = self._client.container_groups.begin_create_or_update(
            self._resource_group, name, group
        ).result()

        ip = result.ip_address.ip if result.ip_address else None
        logger.info(
            "Container deployed: %s at %s:%d", name, ip, port
        )

        return {
            "name": result.name,
            "state": result.provisioning_state,
            "ip_address": ip,
            "port": port,
            "fqdn": result.ip_address.fqdn if result.ip_address else None,
            "os_type": result.os_type,
            "location": result.location,
        }

    def get_status(self, name: str) -> dict[str, Any]:
        """Get the status of a container group."""
        group = self._client.container_groups.get(self._resource_group, name)
        containers = []
        for c in group.containers:
            state = c.instance_view.current_state if c.instance_view else None
            containers.append({
                "name": c.name,
                "state": state.state if state else "Unknown",
                "start_time": str(state.start_time) if state and state.start_time else None,
            })

        return {
            "name": group.name,
            "provisioning_state": group.provisioning_state,
            "ip_address": group.ip_address.ip if group.ip_address else None,
            "containers": containers,
        }

    def get_logs(self, name: str, container_name: Optional[str] = None) -> str:
        """Get logs from a container."""
        container_name = container_name or name
        logs = self._client.containers.list_logs(
            self._resource_group, name, container_name
        )
        return logs.content or ""

    def delete(self, name: str) -> bool:
        """Delete a container group."""
        try:
            self._client.container_groups.begin_delete(
                self._resource_group, name
            ).result()
            logger.info("Container group deleted: %s", name)
            return True
        except Exception as e:
            logger.error("Delete failed: %s", e)
            return False

    def list_deployments(self) -> list[dict[str, Any]]:
        """List all container groups in the resource group."""
        groups = self._client.container_groups.list_by_resource_group(
            self._resource_group
        )
        results = []
        for g in groups:
            results.append({
                "name": g.name,
                "state": g.provisioning_state,
                "ip_address": g.ip_address.ip if g.ip_address else None,
                "location": g.location,
            })
        return results
