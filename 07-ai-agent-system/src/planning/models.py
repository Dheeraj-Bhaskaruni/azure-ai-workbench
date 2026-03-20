"""Pydantic data models for Plans, SubTasks, and execution state."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional
from uuid import uuid4

from pydantic import BaseModel, Field


class ExecutionStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"
    CANCELLED = "cancelled"


class TaskDependency(BaseModel):
    """Directed edge in the task dependency graph."""

    from_task_id: str
    to_task_id: str
    # When True the output of from_task is passed as input to to_task
    pass_output: bool = False


class SubTask(BaseModel):
    """A single unit of work within a Plan."""

    id: str = Field(default_factory=lambda: str(uuid4()))
    name: str
    description: str
    agent_name: str  # Which agent should handle this subtask
    input_data: dict[str, Any] = Field(default_factory=dict)
    # Filled after execution
    output_data: Optional[Any] = None
    status: ExecutionStatus = ExecutionStatus.PENDING
    error: Optional[str] = None
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    retry_count: int = 0
    max_retries: int = 2

    def duration_seconds(self) -> Optional[float]:
        if self.started_at and self.completed_at:
            return (self.completed_at - self.started_at).total_seconds()
        return None


class Plan(BaseModel):
    """A directed acyclic graph of SubTasks generated for a user request."""

    id: str = Field(default_factory=lambda: str(uuid4()))
    goal: str
    subtasks: list[SubTask] = Field(default_factory=list)
    dependencies: list[TaskDependency] = Field(default_factory=list)
    status: ExecutionStatus = ExecutionStatus.PENDING
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    completed_at: Optional[datetime] = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    # ── Graph helpers ────────────────────────────────────────────────────
    def task_by_id(self, task_id: str) -> Optional[SubTask]:
        return next((t for t in self.subtasks if t.id == task_id), None)

    def dependents_of(self, task_id: str) -> list[str]:
        """Return ids of tasks that depend on the given task (downstream)."""
        return [d.to_task_id for d in self.dependencies if d.from_task_id == task_id]

    def prerequisites_of(self, task_id: str) -> list[str]:
        """Return ids of tasks that must complete before the given task (upstream)."""
        return [d.from_task_id for d in self.dependencies if d.to_task_id == task_id]

    def ready_tasks(self) -> list[SubTask]:
        """Return tasks that are PENDING and whose prerequisites are all COMPLETED."""
        completed_ids = {t.id for t in self.subtasks if t.status == ExecutionStatus.COMPLETED}
        result = []
        for task in self.subtasks:
            if task.status != ExecutionStatus.PENDING:
                continue
            prereqs = self.prerequisites_of(task.id)
            if all(p in completed_ids for p in prereqs):
                result.append(task)
        return result

    def is_complete(self) -> bool:
        terminal = {ExecutionStatus.COMPLETED, ExecutionStatus.FAILED, ExecutionStatus.SKIPPED}
        return all(t.status in terminal for t in self.subtasks)

    def has_failures(self) -> bool:
        return any(t.status == ExecutionStatus.FAILED for t in self.subtasks)

    def summary(self) -> dict[str, Any]:
        counts: dict[str, int] = {}
        for t in self.subtasks:
            counts[t.status.value] = counts.get(t.status.value, 0) + 1
        return {
            "plan_id": self.id,
            "goal": self.goal,
            "total_tasks": len(self.subtasks),
            "status_counts": counts,
            "plan_status": self.status.value,
        }
