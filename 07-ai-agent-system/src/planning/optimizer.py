"""Plan Optimizer — learns from past executions to improve future plans."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Optional

from src.config.logging_config import get_logger
from src.planning.models import ExecutionStatus, Plan

logger = get_logger(__name__)


class PlanOptimizer:
    """Analyses historical plan executions and provides routing recommendations.

    Currently implemented as an in-process statistics tracker. In production,
    this would persist agent performance metrics to Cosmos DB and use them to
    inform the TaskDecomposer's agent selection.
    """

    def __init__(self) -> None:
        # agent_name -> {success: int, failure: int, total_duration_seconds: float}
        self._agent_stats: dict[str, dict[str, Any]] = defaultdict(
            lambda: {"success": 0, "failure": 0, "total_duration": 0.0}
        )

    def record_plan(self, plan: Plan) -> None:
        """Ingest completed plan statistics."""
        for task in plan.subtasks:
            stats = self._agent_stats[task.agent_name]
            if task.status == ExecutionStatus.COMPLETED:
                stats["success"] += 1
                if task.duration_seconds():
                    stats["total_duration"] += task.duration_seconds()  # type: ignore[operator]
            elif task.status == ExecutionStatus.FAILED:
                stats["failure"] += 1

        logger.debug("optimizer_plan_recorded", plan_id=plan.id)

    def agent_success_rate(self, agent_name: str) -> float:
        """Return the historical success rate for an agent (0.0 – 1.0)."""
        stats = self._agent_stats.get(agent_name)
        if not stats:
            return 1.0  # Assume perfect for unseen agents
        total = stats["success"] + stats["failure"]
        if total == 0:
            return 1.0
        return stats["success"] / total

    def agent_avg_duration(self, agent_name: str) -> Optional[float]:
        """Return the average task duration in seconds, or None if no data."""
        stats = self._agent_stats.get(agent_name)
        if not stats or stats["success"] == 0:
            return None
        return stats["total_duration"] / stats["success"]

    def recommend_agent(self, agent_names: list[str]) -> str:
        """Given a list of candidate agents, recommend the one with the best track record."""
        if not agent_names:
            return "orchestrator"
        return max(agent_names, key=self.agent_success_rate)

    def optimise(self, plan: Plan) -> Plan:
        """Apply learned preferences to an existing plan (e.g. re-assign failing agents).

        This is a lightweight heuristic pass. Future versions could use RL-based
        scheduling or more sophisticated plan rewriting.
        """
        for task in plan.subtasks:
            if task.status != ExecutionStatus.PENDING:
                continue
            rate = self.agent_success_rate(task.agent_name)
            if rate < 0.5:
                logger.info(
                    "optimizer_reassigning_agent",
                    task_id=task.id,
                    original_agent=task.agent_name,
                    success_rate=rate,
                )
                # Fallback to orchestrator when preferred agent is unreliable
                task.agent_name = "orchestrator"
        return plan

    def stats_report(self) -> dict[str, Any]:
        return {
            agent: {
                "success_rate": self.agent_success_rate(agent),
                "avg_duration_seconds": self.agent_avg_duration(agent),
                "total_executions": s["success"] + s["failure"],
            }
            for agent, s in self._agent_stats.items()
        }
