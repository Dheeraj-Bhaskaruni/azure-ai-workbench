"""Azure ML Workspace connection and management."""

from __future__ import annotations

from typing import Optional

from azure.ai.ml import MLClient
from azure.ai.ml.entities import Workspace
from azure.identity import DefaultAzureCredential, ClientSecretCredential

from src.config.logging_config import get_logger

logger = get_logger(__name__)


class AzureMLWorkspaceManager:
    """Manages Azure ML Workspace connection and lifecycle."""

    def __init__(
        self,
        subscription_id: str,
        resource_group: str,
        workspace_name: str,
        tenant_id: Optional[str] = None,
        client_id: Optional[str] = None,
        client_secret: Optional[str] = None,
    ) -> None:
        self._subscription_id = subscription_id
        self._resource_group = resource_group
        self._workspace_name = workspace_name

        if client_id and client_secret and tenant_id:
            self._credential = ClientSecretCredential(
                tenant_id=tenant_id,
                client_id=client_id,
                client_secret=client_secret,
            )
        else:
            self._credential = DefaultAzureCredential()

        self._client: Optional[MLClient] = None
        logger.info(
            "azure_ml_workspace_manager_init",
            subscription=subscription_id,
            resource_group=resource_group,
            workspace=workspace_name,
        )

    @property
    def client(self) -> MLClient:
        """Lazy-initialized MLClient."""
        if self._client is None:
            self._client = MLClient(
                credential=self._credential,
                subscription_id=self._subscription_id,
                resource_group_name=self._resource_group,
                workspace_name=self._workspace_name,
            )
            logger.info("azure_ml_client_connected", workspace=self._workspace_name)
        return self._client

    def get_workspace_info(self) -> dict:
        """Return workspace metadata."""
        ws = self.client.workspaces.get(self._workspace_name)
        return {
            "name": ws.name,
            "location": ws.location,
            "resource_group": self._resource_group,
            "storage_account": ws.storage_account,
            "key_vault": ws.key_vault,
            "application_insights": ws.application_insights,
        }

    def verify_connection(self) -> bool:
        """Verify that the workspace is reachable."""
        try:
            self.client.workspaces.get(self._workspace_name)
            logger.info("azure_ml_connection_verified", workspace=self._workspace_name)
            return True
        except Exception as e:
            logger.error("azure_ml_connection_failed", error=str(e))
            return False
