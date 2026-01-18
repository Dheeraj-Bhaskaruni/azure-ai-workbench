"""Client for Label Studio API integration."""

from typing import Any

import httpx

from src.config.logging_config import get_logger

logger = get_logger(__name__)


class LabelStudioClient:
    """Integration client for Label Studio annotation platform."""

    def __init__(self, base_url: str = "http://localhost:8080", api_key: str = "") -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self._client: httpx.AsyncClient | None = None

    async def connect(self) -> None:
        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            headers={"Authorization": f"Token {self.api_key}"},
            timeout=30,
        )

    async def close(self) -> None:
        if self._client:
            await self._client.aclose()

    async def _request(self, method: str, endpoint: str, **kwargs) -> dict[str, Any]:
        assert self._client is not None
        response = await self._client.request(method, f"/api{endpoint}", **kwargs)
        response.raise_for_status()
        return response.json() if response.content else {}

    async def create_project(
        self,
        title: str,
        description: str = "",
        label_config: str = "",
    ) -> dict[str, Any]:
        """Create a new Label Studio project."""
        data = {"title": title, "description": description}
        if label_config:
            data["label_config"] = label_config
        result = await self._request("POST", "/projects/", json=data)
        logger.info("project_created", project_id=result.get("id"), title=title)
        return result

    async def get_project(self, project_id: int) -> dict[str, Any]:
        """Get project details."""
        return await self._request("GET", f"/projects/{project_id}/")

    async def list_projects(self) -> list[dict[str, Any]]:
        """List all projects."""
        result = await self._request("GET", "/projects/")
        return result.get("results", [])

    async def import_tasks(
        self,
        project_id: int,
        tasks: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Import tasks into a project."""
        result = await self._request(
            "POST", f"/projects/{project_id}/import", json=tasks,
        )
        logger.info("tasks_imported", project_id=project_id, count=len(tasks))
        return result

    async def export_annotations(
        self,
        project_id: int,
        export_type: str = "JSON",
    ) -> list[dict[str, Any]]:
        """Export annotations from a project."""
        result = await self._request(
            "GET",
            f"/projects/{project_id}/export",
            params={"exportType": export_type},
        )
        if isinstance(result, list):
            logger.info("annotations_exported", project_id=project_id, count=len(result))
            return result
        return []

    async def get_project_stats(self, project_id: int) -> dict[str, Any]:
        """Get annotation statistics for a project."""
        project = await self.get_project(project_id)
        return {
            "total_tasks": project.get("task_number", 0),
            "total_annotations": project.get("num_tasks_with_annotations", 0),
            "completed_tasks": project.get("num_tasks_with_annotations", 0),
            "pending_tasks": project.get("task_number", 0) - project.get("num_tasks_with_annotations", 0),
        }

    async def delete_project(self, project_id: int) -> None:
        """Delete a project."""
        assert self._client is not None
        response = await self._client.delete(f"/api/projects/{project_id}/")
        response.raise_for_status()
        logger.info("project_deleted", project_id=project_id)
