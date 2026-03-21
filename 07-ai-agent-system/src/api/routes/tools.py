"""Tool listing and registration routes."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException

from src.api.schemas import ToolInfo, ToolRegisterRequest
from src.tools.base import Tool, ToolResult

router = APIRouter(prefix="/tools", tags=["Tools"])


def _get_tool_registry() -> Any:
    from src.api.main import get_tool_registry

    return get_tool_registry()


@router.get("", response_model=list[ToolInfo])
async def list_tools(registry: Any = Depends(_get_tool_registry)) -> list[ToolInfo]:
    """List all registered tools and their schemas."""
    return [
        ToolInfo(
            name=t.name,
            description=t.description,
            parameters_schema=t.parameters_schema,
        )
        for t in registry.list_tools()
    ]


@router.post("", response_model=dict)
async def register_tool(
    request: ToolRegisterRequest,
    registry: Any = Depends(_get_tool_registry),
) -> dict:
    """Register a custom tool at runtime.

    The tool is backed by a DynamicTool that delegates execution via its
    parameters schema. For tools with executable implementations, provide a
    Python async function body as the `implementation` field.
    """
    if request.name in registry:
        raise HTTPException(
            status_code=409, detail=f"Tool '{request.name}' already registered."
        )

    # Create a no-op placeholder tool for schema registration
    class DynamicTool(Tool):
        name = request.name
        description = request.description
        parameters_schema = request.parameters_schema

        async def execute(self, **kwargs: Any) -> ToolResult:
            return ToolResult.fail("Dynamic tool has no implementation.")

    registry.register(DynamicTool())
    return {"registered": request.name, "status": "ok"}


@router.delete("/{name}", response_model=dict)
async def unregister_tool(
    name: str,
    registry: Any = Depends(_get_tool_registry),
) -> dict:
    """Unregister a tool by name."""
    if name not in registry:
        raise HTTPException(status_code=404, detail=f"Tool '{name}' not found.")
    registry.unregister(name)
    return {"unregistered": name}
