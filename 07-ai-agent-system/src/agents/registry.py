"""Agent Registry — discover and manage available agents."""

from __future__ import annotations

from typing import Any, Optional

from src.config.logging_config import get_logger

logger = get_logger(__name__)


class AgentRegistry:
    """Central catalogue for agent discovery and instantiation.

    Used by the Orchestrator and PlanExecutor to route tasks to the correct agent.
    """

    _instance: Optional["AgentRegistry"] = None

    def __init__(self) -> None:
        # agent_name -> agent instance
        self._agents: dict[str, Any] = {}

    # ── Singleton ────────────────────────────────────────────────────────
    @classmethod
    def get_instance(cls) -> "AgentRegistry":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    @classmethod
    def reset(cls) -> None:
        cls._instance = None

    # ── Registration ─────────────────────────────────────────────────────
    def register(self, agent: Any) -> None:
        """Register an agent instance."""
        self._agents[agent.name] = agent
        logger.debug("agent_registered", agent=agent.name)

    def unregister(self, name: str) -> None:
        self._agents.pop(name, None)

    # ── Discovery ────────────────────────────────────────────────────────
    def get(self, name: str) -> Optional[Any]:
        return self._agents.get(name)

    def list_agents(self) -> list[Any]:
        return list(self._agents.values())

    def list_names(self) -> list[str]:
        return list(self._agents.keys())

    def agent_capabilities(self) -> list[dict[str, Any]]:
        """Return a list of agent capability descriptors for the API."""
        return [
            {
                "name": a.name,
                "description": a.description,
                "allowed_tools": a.allowed_tools,
            }
            for a in self._agents.values()
        ]

    def __len__(self) -> int:
        return len(self._agents)

    def __contains__(self, name: str) -> bool:
        return name in self._agents
