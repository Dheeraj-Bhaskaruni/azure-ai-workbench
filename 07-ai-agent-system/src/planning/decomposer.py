"""Task Decomposer — breaks a high-level goal into a dependency-ordered Plan."""

from __future__ import annotations

import json
from typing import Any, Optional

from src.config.logging_config import get_logger
from src.planning.models import Plan, SubTask, TaskDependency

logger = get_logger(__name__)

_DECOMPOSE_SYSTEM = """You are a planning agent. Given a user goal, decompose it into a list of
concrete subtasks that can be executed by specialised AI agents.

Available agents and their roles:
- research_agent: web search, fact finding, summarisation, document analysis
- code_agent: code generation, debugging, refactoring, writing tests
- data_agent: data analysis, visualisation, statistical summaries, SQL queries
- reviewer_agent: code review, quality checks, security scanning, output validation
- orchestrator: coordinate multiple agents or handle general tasks

Return ONLY a valid JSON object (no markdown) with this structure:
{
  "subtasks": [
    {
      "id": "t1",
      "name": "Short task name",
      "description": "What needs to be done",
      "agent_name": "research_agent",
      "input_data": {}
    }
  ],
  "dependencies": [
    {"from_task_id": "t1", "to_task_id": "t2", "pass_output": true}
  ]
}

Rules:
1. Prefer parallelism — only add a dependency when task B genuinely needs task A's output.
2. Assign each task to the most appropriate agent.
3. Keep subtasks focused and achievable (one clear outcome per task).
4. Maximum 8 subtasks per plan.
"""


class TaskDecomposer:
    """Uses GPT-4o to decompose a complex goal into a structured Plan."""

    def __init__(self, openai_client: Optional[Any] = None) -> None:
        self._client = openai_client

    def _ensure_client(self) -> None:
        if self._client is None:
            try:
                from src.azure_integration.openai_client import get_openai_client

                self._client = get_openai_client()
            except Exception as exc:
                logger.warning("decomposer_no_client", error=str(exc))

    async def decompose(self, goal: str, context: Optional[str] = None) -> Plan:
        """Decompose *goal* into a Plan with ordered SubTasks."""
        self._ensure_client()

        if self._client is None:
            # Fallback: single task assigned to orchestrator
            return self._single_task_plan(goal)

        prompt = f"Goal: {goal}"
        if context:
            prompt += f"\n\nAdditional context: {context}"

        try:
            from src.config.settings import get_settings

            settings = get_settings()
            response = await self._client.chat.completions.create(
                model=settings.azure_openai_deployment,
                messages=[
                    {"role": "system", "content": _DECOMPOSE_SYSTEM},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.1,
                max_tokens=2048,
                response_format={"type": "json_object"},
            )
            raw = response.choices[0].message.content or "{}"
            data = json.loads(raw)
            return self._build_plan(goal, data)
        except Exception as exc:
            logger.warning("decompose_failed", error=str(exc))
            return self._single_task_plan(goal)

    # ── Private helpers ─────────────────────────────────────────────────
    def _build_plan(self, goal: str, data: dict[str, Any]) -> Plan:
        subtasks = [
            SubTask(
                id=t.get("id", f"t{i}"),
                name=t.get("name", f"Task {i}"),
                description=t.get("description", ""),
                agent_name=t.get("agent_name", "orchestrator"),
                input_data=t.get("input_data", {}),
            )
            for i, t in enumerate(data.get("subtasks", []), start=1)
        ]

        # Re-map textual ids to SubTask ids
        id_map = {t.id: t.id for t in subtasks}
        dependencies = [
            TaskDependency(
                from_task_id=id_map.get(d.get("from_task_id", ""), ""),
                to_task_id=id_map.get(d.get("to_task_id", ""), ""),
                pass_output=d.get("pass_output", False),
            )
            for d in data.get("dependencies", [])
            if d.get("from_task_id") in id_map and d.get("to_task_id") in id_map
        ]

        logger.info(
            "plan_created",
            goal=goal[:60],
            num_tasks=len(subtasks),
            num_deps=len(dependencies),
        )
        return Plan(goal=goal, subtasks=subtasks, dependencies=dependencies)

    def _single_task_plan(self, goal: str) -> Plan:
        task = SubTask(
            name="Execute goal",
            description=goal,
            agent_name="orchestrator",
        )
        return Plan(goal=goal, subtasks=[task])
