"""Shared pytest fixtures: mock LLM client, tool registry, agent registry, FastAPI test client."""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from httpx import AsyncClient

from src.agents.registry import AgentRegistry
from src.config.settings import reset_settings
from src.memory.episodic import EpisodicMemory
from src.memory.semantic import SemanticMemory
from src.memory.working import WorkingMemory
from src.tools.registry import ToolRegistry


# ── Helpers ───────────────────────────────────────────────────────────────────

def make_chat_completion(content: str = "Final Answer: Test answer.") -> MagicMock:
    """Build a mock OpenAI ChatCompletion response (no tool calls)."""
    choice = MagicMock()
    choice.message.content = content
    choice.message.tool_calls = None
    response = MagicMock()
    response.choices = [choice]
    response.model = "gpt-4o"
    response.usage.prompt_tokens = 100
    response.usage.completion_tokens = 50
    return response


def make_tool_call_completion(tool_name: str, args: dict[str, Any]) -> MagicMock:
    """Build a mock OpenAI ChatCompletion response with a function/tool call."""
    tool_call = MagicMock()
    tool_call.id = "call_abc123"
    tool_call.function.name = tool_name
    tool_call.function.arguments = json.dumps(args)

    choice = MagicMock()
    choice.message.content = None
    choice.message.tool_calls = [tool_call]

    response = MagicMock()
    response.choices = [choice]
    return response


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture(autouse=True)
def reset_singletons():
    """Reset global singletons before each test to ensure isolation."""
    ToolRegistry.reset()
    AgentRegistry.reset()
    reset_settings()
    yield
    ToolRegistry.reset()
    AgentRegistry.reset()
    reset_settings()


@pytest.fixture
def mock_openai_client() -> AsyncMock:
    """AsyncMock that returns a final-answer completion by default."""
    client = AsyncMock()
    client.chat.completions.create = AsyncMock(
        return_value=make_chat_completion("Final Answer: Mocked response.")
    )
    return client


@pytest.fixture
def tool_registry() -> ToolRegistry:
    from src.tools.builtin import CalculatorTool, CodeExecutorTool, WebSearchTool

    reg = ToolRegistry.get_instance()
    reg.register(CalculatorTool())
    reg.register(WebSearchTool())
    reg.register(CodeExecutorTool())
    return reg


@pytest.fixture
def agent_registry() -> AgentRegistry:
    from src.agents.code import CodeAgent
    from src.agents.data import DataAgent
    from src.agents.research import ResearchAgent
    from src.agents.reviewer import ReviewerAgent

    reg = AgentRegistry.get_instance()
    reg.register(ResearchAgent())
    reg.register(CodeAgent())
    reg.register(DataAgent())
    reg.register(ReviewerAgent())
    return reg


@pytest.fixture
def working_memory() -> WorkingMemory:
    return WorkingMemory(max_tokens=4000)


@pytest.fixture
def episodic_memory() -> EpisodicMemory:
    return EpisodicMemory(cosmos_client=None)  # Uses fallback in-memory mode


@pytest.fixture
def semantic_memory() -> SemanticMemory:
    return SemanticMemory(cosmos_client=None)  # Uses fallback in-memory mode


@pytest.fixture
def test_app():
    """FastAPI TestClient with all singletons pre-wired (bypasses lifespan)."""
    from src.agents.code import CodeAgent
    from src.agents.data import DataAgent
    from src.agents.orchestrator import Orchestrator
    from src.agents.research import ResearchAgent
    from src.agents.reviewer import ReviewerAgent
    from src.api.main import app
    from src.tools.builtin import CalculatorTool, WebSearchTool

    reg = ToolRegistry.get_instance()
    reg.register(CalculatorTool())
    reg.register(WebSearchTool())

    areg = AgentRegistry.get_instance()
    for a in [ResearchAgent(), CodeAgent(), DataAgent(), ReviewerAgent()]:
        areg.register(a)

    import src.api.main as main_mod

    main_mod._tool_registry = reg
    main_mod._memories = {"episodic": EpisodicMemory(), "semantic": SemanticMemory()}
    orch = Orchestrator(
        agent_registry=areg,
        tool_registry=reg,
    )
    main_mod._orchestrator = orch

    # Use TestClient without triggering lifespan (singletons already wired above)
    with TestClient(app, raise_server_exceptions=False) as client:
        yield client
    # Restore None so other tests aren't affected
    main_mod._tool_registry = None
    main_mod._memories = None
    main_mod._orchestrator = None
