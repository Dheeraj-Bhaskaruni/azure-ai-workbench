"""Multi-Agent Orchestrator — decomposes tasks, routes to agents, manages execution."""

from __future__ import annotations

import asyncio
import uuid
from datetime import datetime, timezone
from typing import Any, Callable, Optional

from src.agents.base import AgentResponse, BaseAgent
from src.agents.registry import AgentRegistry
from src.config.logging_config import get_logger
from src.memory.episodic import EpisodicMemory
from src.memory.base import MemoryEntry
from src.planning.decomposer import TaskDecomposer
from src.planning.executor import PlanExecutor
from src.planning.models import ExecutionStatus, Plan
from src.planning.optimizer import PlanOptimizer
from src.tools.registry import ToolRegistry

logger = get_logger(__name__)

ProgressCallback = Callable[[dict[str, Any]], None]


class Orchestrator:
    """Top-level coordinator that breaks complex tasks into Plans and executes them.

    This is the entry point for all multi-agent workflows. Single-agent tasks
    are routed directly to the appropriate specialised agent.
    """

    name = "orchestrator"
    description = "Coordinates multiple agents to accomplish complex multi-step tasks."

    def __init__(
        self,
        agent_registry: Optional[AgentRegistry] = None,
        tool_registry: Optional[ToolRegistry] = None,
        openai_client: Optional[Any] = None,
        episodic_memory: Optional[EpisodicMemory] = None,
        on_progress: Optional[ProgressCallback] = None,
    ) -> None:
        self._agents = agent_registry or AgentRegistry.get_instance()
        self._tools = tool_registry or ToolRegistry.get_instance()
        self._client = openai_client
        self._episodic = episodic_memory or EpisodicMemory()
        self._decomposer = TaskDecomposer(openai_client=openai_client)
        self._optimizer = PlanOptimizer()
        self._on_progress = on_progress

        # Active task tracking for status polling
        self._tasks: dict[str, dict[str, Any]] = {}

    # ── Public API ───────────────────────────────────────────────────────
    async def submit_task(
        self,
        goal: str,
        context: Optional[dict[str, Any]] = None,
        on_progress: Optional[ProgressCallback] = None,
    ) -> str:
        """Submit a task asynchronously; returns a task_id for status polling."""
        task_id = str(uuid.uuid4())
        self._tasks[task_id] = {
            "id": task_id,
            "goal": goal,
            "status": "pending",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "plan": None,
            "result": None,
            "error": None,
        }
        # Fire-and-forget execution
        asyncio.create_task(
            self._execute_task(task_id, goal, context, on_progress or self._on_progress)
        )
        return task_id

    async def execute_now(
        self,
        goal: str,
        context: Optional[dict[str, Any]] = None,
        on_progress: Optional[ProgressCallback] = None,
    ) -> dict[str, Any]:
        """Execute a task synchronously and return the result dict."""
        task_id = str(uuid.uuid4())
        self._tasks[task_id] = {
            "id": task_id,
            "goal": goal,
            "status": "pending",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "plan": None,
            "result": None,
            "error": None,
        }
        await self._execute_task(task_id, goal, context, on_progress or self._on_progress)
        return self._tasks[task_id]

    def get_task_status(self, task_id: str) -> Optional[dict[str, Any]]:
        return self._tasks.get(task_id)

    def list_tasks(self) -> list[dict[str, Any]]:
        return list(self._tasks.values())

    # ── Direct agent invocation ───────────────────────────────────────────
    async def invoke_agent(
        self, agent_name: str, task: str, context: Optional[dict[str, Any]] = None
    ) -> AgentResponse:
        """Directly invoke a named agent without planning."""
        agent = self._agents.get(agent_name)
        if agent is None:
            raise ValueError(f"Agent '{agent_name}' not found in registry")
        return await agent.run_full(task, context=context)

    # ── Private execution ─────────────────────────────────────────────────
    async def _execute_task(
        self,
        task_id: str,
        goal: str,
        context: Optional[dict[str, Any]],
        on_progress: Optional[ProgressCallback],
    ) -> None:
        task_state = self._tasks[task_id]
        task_state["status"] = "running"
        self._emit(on_progress, {"event": "task_started", "task_id": task_id, "goal": goal})

        try:
            # ── Decompose ───────────────────────────────────────────────
            plan = await self._decomposer.decompose(goal, context=str(context) if context else None)
            plan = self._optimizer.optimise(plan)
            task_state["plan"] = plan.model_dump()
            self._emit(
                on_progress,
                {
                    "event": "plan_ready",
                    "task_id": task_id,
                    "num_subtasks": len(plan.subtasks),
                },
            )

            # ── Execute ─────────────────────────────────────────────────
            executor = PlanExecutor(
                agent_registry=self._agents,
                on_progress=on_progress,
            )
            completed_plan = await executor.execute(plan)
            self._optimizer.record_plan(completed_plan)

            # ── Collect results ─────────────────────────────────────────
            results = {
                t.name: t.output_data
                for t in completed_plan.subtasks
                if t.status == ExecutionStatus.COMPLETED
            }

            # Synthesise a final answer from all subtask outputs
            final_answer = await self._synthesise(goal, completed_plan)

            # Persist to episodic memory
            await self._episodic.store(
                MemoryEntry(
                    content=f"Task: {goal}\nResult: {final_answer[:1000]}",
                    metadata={"task_id": task_id, "plan_id": plan.id},
                    source="orchestrator",
                    memory_type="episodic",
                )
            )

            task_state["status"] = "completed" if not completed_plan.has_failures() else "partial"
            task_state["result"] = {
                "answer": final_answer,
                "subtask_results": results,
                "plan_summary": completed_plan.summary(),
            }
            self._emit(
                on_progress,
                {"event": "task_completed", "task_id": task_id, "status": task_state["status"]},
            )

        except Exception as exc:  # noqa: BLE001
            logger.error("orchestrator_error", task_id=task_id, error=str(exc))
            task_state["status"] = "failed"
            task_state["error"] = str(exc)
            self._emit(on_progress, {"event": "task_failed", "task_id": task_id, "error": str(exc)})

    async def _synthesise(self, goal: str, plan: Plan) -> str:
        """Ask GPT-4o to synthesise a coherent final answer from all subtask outputs."""
        outputs = []
        for task in plan.subtasks:
            if task.status == ExecutionStatus.COMPLETED and task.output_data:
                outputs.append(f"[{task.name}]: {str(task.output_data)[:800]}")

        if not outputs:
            return "All subtasks failed or produced no output."

        if self._client is None:
            try:
                from src.azure_integration.openai_client import get_openai_client

                self._client = get_openai_client()
            except Exception:
                # No LLM available — just concatenate outputs
                return "\n\n".join(outputs)

        from src.config.settings import get_settings

        settings = get_settings()
        prompt = (
            f"Original goal: {goal}\n\n"
            f"Results from specialised agents:\n" + "\n\n".join(outputs) + "\n\n"
            "Synthesise a comprehensive, well-structured final answer to the original goal."
        )
        try:
            response = await self._client.chat.completions.create(
                model=settings.azure_openai_deployment,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.2,
                max_tokens=2048,
            )
            return response.choices[0].message.content or "\n\n".join(outputs)
        except Exception:
            return "\n\n".join(outputs)

    def _emit(self, callback: Optional[ProgressCallback], event: dict[str, Any]) -> None:
        if callback:
            try:
                callback(event)
            except Exception:
                pass
