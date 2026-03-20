"""Plan Executor — runs SubTasks in dependency order with asyncio parallelism."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from typing import Any, Callable, Optional

from src.config.logging_config import get_logger
from src.config.settings import get_settings
from src.planning.models import ExecutionStatus, Plan, SubTask

logger = get_logger(__name__)

# Callback type: receives progress events for WebSocket streaming
ProgressCallback = Callable[[dict[str, Any]], None]


class PlanExecutor:
    """Executes a Plan, respecting dependency order and parallelising independent tasks.

    Agents are resolved by name through the AgentRegistry, which must be
    passed at construction time.
    """

    def __init__(
        self,
        agent_registry: Any,  # AgentRegistry — avoid circular import
        max_parallel: Optional[int] = None,
        on_progress: Optional[ProgressCallback] = None,
    ) -> None:
        self._registry = agent_registry
        settings = get_settings()
        self._max_parallel = max_parallel or settings.max_parallel_tasks
        self._on_progress = on_progress

    async def execute(self, plan: Plan) -> Plan:
        """Execute the plan and return the (mutated) plan with final status."""
        plan.status = ExecutionStatus.RUNNING
        self._emit({"event": "plan_started", "plan_id": plan.id, "goal": plan.goal})

        semaphore = asyncio.Semaphore(self._max_parallel)

        while not plan.is_complete():
            ready = plan.ready_tasks()
            if not ready:
                # Check for deadlock: there are non-complete tasks but none ready
                non_terminal = [
                    t for t in plan.subtasks
                    if t.status not in (
                        ExecutionStatus.COMPLETED,
                        ExecutionStatus.FAILED,
                        ExecutionStatus.SKIPPED,
                    )
                ]
                if non_terminal:
                    logger.error("plan_deadlock", plan_id=plan.id)
                    for t in non_terminal:
                        t.status = ExecutionStatus.FAILED
                        t.error = "Deadlock: prerequisites never completed"
                break

            # Execute ready tasks in parallel (up to semaphore limit)
            await asyncio.gather(
                *[self._run_task(plan, task, semaphore) for task in ready]
            )

            # Stop early if a task failed and there are no retries left
            if plan.has_failures():
                failed = [t for t in plan.subtasks if t.status == ExecutionStatus.FAILED]
                if any(t.retry_count >= t.max_retries for t in failed):
                    logger.warning("plan_aborted_on_failure", plan_id=plan.id)
                    # Mark remaining pending tasks as skipped
                    for t in plan.subtasks:
                        if t.status == ExecutionStatus.PENDING:
                            t.status = ExecutionStatus.SKIPPED
                    break

        plan.completed_at = datetime.now(timezone.utc)
        plan.status = ExecutionStatus.FAILED if plan.has_failures() else ExecutionStatus.COMPLETED

        self._emit({"event": "plan_completed", "plan_id": plan.id, "status": plan.status.value})
        return plan

    # ── Private ──────────────────────────────────────────────────────────
    async def _run_task(
        self, plan: Plan, task: SubTask, semaphore: asyncio.Semaphore
    ) -> None:
        async with semaphore:
            # Inject outputs from prerequisite tasks if pass_output=True
            for dep in plan.dependencies:
                if dep.to_task_id == task.id and dep.pass_output:
                    source = plan.task_by_id(dep.from_task_id)
                    if source and source.output_data is not None:
                        task.input_data["upstream_output"] = source.output_data

            task.status = ExecutionStatus.RUNNING
            task.started_at = datetime.now(timezone.utc)
            self._emit(
                {"event": "task_started", "task_id": task.id, "task_name": task.name,
                 "agent": task.agent_name}
            )

            agent = self._registry.get(task.agent_name)
            if agent is None:
                task.status = ExecutionStatus.FAILED
                task.error = f"Agent '{task.agent_name}' not found in registry"
                task.completed_at = datetime.now(timezone.utc)
                self._emit({"event": "task_failed", "task_id": task.id, "error": task.error})
                return

            try:
                settings = get_settings()
                result = await asyncio.wait_for(
                    agent.run(task.description, context=task.input_data),
                    timeout=settings.agent_timeout_seconds,
                )
                task.output_data = result
                task.status = ExecutionStatus.COMPLETED
                task.completed_at = datetime.now(timezone.utc)
                self._emit(
                    {"event": "task_completed", "task_id": task.id, "task_name": task.name}
                )
                logger.info(
                    "task_completed",
                    task_id=task.id,
                    duration=task.duration_seconds(),
                )
            except asyncio.TimeoutError:
                task.status = ExecutionStatus.FAILED
                task.error = "Task timed out"
                task.completed_at = datetime.now(timezone.utc)
                self._emit({"event": "task_failed", "task_id": task.id, "error": task.error})
                logger.error("task_timeout", task_id=task.id)
            except Exception as exc:  # noqa: BLE001
                task.retry_count += 1
                if task.retry_count <= task.max_retries:
                    # Reset to pending for retry in next ready_tasks() sweep
                    task.status = ExecutionStatus.PENDING
                    task.started_at = None
                    logger.warning("task_retrying", task_id=task.id, attempt=task.retry_count)
                else:
                    task.status = ExecutionStatus.FAILED
                    task.error = str(exc)
                    task.completed_at = datetime.now(timezone.utc)
                    self._emit(
                        {"event": "task_failed", "task_id": task.id, "error": task.error}
                    )
                    logger.error("task_failed", task_id=task.id, error=str(exc))

    def _emit(self, event: dict[str, Any]) -> None:
        if self._on_progress:
            try:
                self._on_progress(event)
            except Exception:
                pass
