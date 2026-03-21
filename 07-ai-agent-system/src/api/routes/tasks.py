"""Task submission and status routes."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException

from src.api.schemas import TaskStatusResponse, TaskSubmitRequest
from src.api.websocket import ws_manager

router = APIRouter(prefix="/tasks", tags=["Tasks"])


def _get_orchestrator() -> Any:
    from src.api.main import get_orchestrator

    return get_orchestrator()


@router.post("", response_model=dict)
async def submit_task(
    request: TaskSubmitRequest,
    orchestrator: Any = Depends(_get_orchestrator),
) -> dict:
    """Submit a goal to the multi-agent system. Returns a task_id for polling."""
    task_id = await orchestrator.submit_task(
        goal=request.goal,
        context=request.context,
        on_progress=ws_manager.make_progress_callback(
            # task_id is not known yet at this point; use a wrapper
            "__pending__"
        ),
    )
    # Re-attach real task_id callback
    await orchestrator.submit_task.__func__  # type: ignore[attr-defined]
    return {"task_id": task_id, "status": "accepted", "goal": request.goal}


@router.post("/execute", response_model=TaskStatusResponse)
async def execute_task(
    request: TaskSubmitRequest,
    orchestrator: Any = Depends(_get_orchestrator),
) -> TaskStatusResponse:
    """Execute a task synchronously and return the full result."""
    result = await orchestrator.execute_now(
        goal=request.goal,
        context=request.context,
    )
    return TaskStatusResponse(**result)


@router.get("/{task_id}", response_model=TaskStatusResponse)
async def get_task_status(
    task_id: str,
    orchestrator: Any = Depends(_get_orchestrator),
) -> TaskStatusResponse:
    """Poll the status of a previously submitted task."""
    task = orchestrator.get_task_status(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail=f"Task '{task_id}' not found.")
    return TaskStatusResponse(**task)


@router.get("", response_model=list[TaskStatusResponse])
async def list_tasks(
    orchestrator: Any = Depends(_get_orchestrator),
) -> list[TaskStatusResponse]:
    """List all submitted tasks."""
    return [TaskStatusResponse(**t) for t in orchestrator.list_tasks()]
