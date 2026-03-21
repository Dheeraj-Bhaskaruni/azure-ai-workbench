"""Agent listing and direct invocation routes."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException

from src.api.schemas import AgentCapability, AgentInvokeRequest, AgentInvokeResponse

router = APIRouter(prefix="/agents", tags=["Agents"])


def _get_orchestrator() -> Any:
    from src.api.main import get_orchestrator

    return get_orchestrator()


@router.get("", response_model=list[AgentCapability])
async def list_agents(orchestrator: Any = Depends(_get_orchestrator)) -> list[AgentCapability]:
    """List all registered agents and their capabilities."""
    caps = orchestrator._agents.agent_capabilities()
    return [AgentCapability(**c) for c in caps]


@router.post("/{name}/invoke", response_model=AgentInvokeResponse)
async def invoke_agent(
    name: str,
    request: AgentInvokeRequest,
    orchestrator: Any = Depends(_get_orchestrator),
) -> AgentInvokeResponse:
    """Directly invoke a named agent and return the full response."""
    try:
        response = await orchestrator.invoke_agent(name, request.task, context=request.context)
        return AgentInvokeResponse(
            agent_name=response.agent_name,
            task=response.task,
            answer=response.answer,
            steps=[s.model_dump() for s in response.steps],
            tool_calls=response.tool_calls,
            success=response.success,
            error=response.error,
            duration_seconds=response.duration_seconds(),
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc)) from exc
