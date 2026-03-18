"""Tool Registry — central catalogue for discovering and invoking tools."""

from __future__ import annotations

from typing import Any, Optional

from src.config.logging_config import get_logger
from src.tools.base import Tool, ToolResult

logger = get_logger(__name__)


class ToolRegistry:
    """Singleton-style registry that manages all available tools.

    Agents obtain the shared instance via ``ToolRegistry.get_instance()``,
    but separate instances can be created for isolation in tests.
    """

    _instance: Optional["ToolRegistry"] = None

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    # ── Singleton access ─────────────────────────────────────────────────
    @classmethod
    def get_instance(cls) -> "ToolRegistry":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    @classmethod
    def reset(cls) -> None:
        """Reset the global instance (useful in tests)."""
        cls._instance = None

    # ── Registration ─────────────────────────────────────────────────────
    def register(self, tool: Tool) -> None:
        """Register a tool, overwriting any previous entry with the same name."""
        self._tools[tool.name] = tool
        logger.debug("tool_registered", tool=tool.name)

    def unregister(self, name: str) -> None:
        self._tools.pop(name, None)

    # ── Discovery ────────────────────────────────────────────────────────
    def get(self, name: str) -> Optional[Tool]:
        return self._tools.get(name)

    def list_tools(self) -> list[Tool]:
        return list(self._tools.values())

    def list_names(self) -> list[str]:
        return list(self._tools.keys())

    def to_openai_functions(self) -> list[dict[str, Any]]:
        """Render all registered tools as OpenAI function-calling descriptors."""
        return [t.to_openai_function() for t in self._tools.values()]

    def to_openai_functions_for(self, names: list[str]) -> list[dict[str, Any]]:
        """Render a specific subset of tools as OpenAI function descriptors."""
        result = []
        for name in names:
            t = self._tools.get(name)
            if t:
                result.append(t.to_openai_function())
        return result

    # ── Invocation ───────────────────────────────────────────────────────
    async def invoke(self, name: str, **kwargs: Any) -> ToolResult:
        """Look up and execute a tool by name."""
        tool = self._tools.get(name)
        if not tool:
            return ToolResult.fail(f"Unknown tool: '{name}'")

        logger.info("tool_invoked", tool=name, kwargs=list(kwargs.keys()))
        try:
            result = await tool.execute(**kwargs)
        except Exception as exc:  # noqa: BLE001
            logger.error("tool_error", tool=name, error=str(exc))
            result = ToolResult.fail(str(exc))

        if result.success:
            logger.debug("tool_succeeded", tool=name)
        else:
            logger.warning("tool_failed", tool=name, error=result.error)

        return result

    def __len__(self) -> int:
        return len(self._tools)

    def __contains__(self, name: str) -> bool:
        return name in self._tools
