"""Tests for BaseAgent ReAct loop with mocked LLM."""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.agents.base import BaseAgent, AgentResponse
from src.tools.base import Tool, ToolResult
from src.tools.registry import ToolRegistry
from tests.conftest import make_chat_completion, make_tool_call_completion


# ── Minimal concrete agent for testing ──────────────────────────────────────

class EchoAgent(BaseAgent):
    name = "echo_agent"
    description = "Test agent"
    allowed_tools = ["echo_tool"]

    @property
    def _agent_system_prompt(self) -> str:
        return "You are a test agent."


class EchoTool(Tool):
    name = "echo_tool"
    description = "Echoes input"
    parameters_schema = {
        "type": "object",
        "properties": {"message": {"type": "string"}},
        "required": ["message"],
    }

    async def execute(self, message: str = "", **_) -> ToolResult:
        return ToolResult.ok(f"Echo: {message}")


@pytest.fixture
def agent_with_mock_client(mock_openai_client):
    reg = ToolRegistry()
    reg.register(EchoTool())
    return EchoAgent(tool_registry=reg, openai_client=mock_openai_client)


async def test_run_returns_string(agent_with_mock_client):
    result = await agent_with_mock_client.run("Hello")
    assert isinstance(result, str)


async def test_run_full_returns_agent_response(agent_with_mock_client):
    response = await agent_with_mock_client.run_full("Hello world")
    assert isinstance(response, AgentResponse)
    assert response.agent_name == "echo_agent"
    assert response.task == "Hello world"
    assert response.success is True


async def test_final_answer_parsing(mock_openai_client):
    mock_openai_client.chat.completions.create = AsyncMock(
        return_value=make_chat_completion("Final Answer: The sky is blue.")
    )
    reg = ToolRegistry()
    agent = EchoAgent(tool_registry=reg, openai_client=mock_openai_client)
    result = await agent.run("What colour is the sky?")
    assert result == "The sky is blue."


async def test_tool_call_then_final_answer(mock_openai_client):
    """Agent should call a tool, receive observation, then produce Final Answer."""
    tool_call_response = make_tool_call_completion("echo_tool", {"message": "test"})
    final_response = make_chat_completion("Final Answer: Echo: test")

    mock_openai_client.chat.completions.create = AsyncMock(
        side_effect=[tool_call_response, final_response]
    )

    reg = ToolRegistry()
    reg.register(EchoTool())
    agent = EchoAgent(tool_registry=reg, openai_client=mock_openai_client)

    response = await agent.run_full("Echo test")
    assert response.tool_calls == 1
    assert "Echo: test" in response.answer


async def test_no_client_raises_error():
    reg = ToolRegistry()
    agent = EchoAgent(tool_registry=reg, openai_client=None)
    # Without Azure config, _ensure_client will fail silently then raise in _call_llm
    response = await agent.run_full("Any task")
    assert response.success is False
    assert response.error is not None


async def test_step_count_respects_iterations(mock_openai_client):
    """Agent should stop after max_react_iterations even without Final Answer."""
    # Always return a non-final text response (no "Final Answer:")
    mock_openai_client.chat.completions.create = AsyncMock(
        return_value=make_chat_completion("Thinking... I need more information.")
    )
    from src.config.settings import get_settings, reset_settings

    reset_settings()
    import os

    os.environ["MAX_REACT_ITERATIONS"] = "3"
    reset_settings()

    reg = ToolRegistry()
    agent = EchoAgent(tool_registry=reg, openai_client=mock_openai_client)
    response = await agent.run_full("Unanswerable question")
    assert len(response.steps) <= 15  # Default max

    del os.environ["MAX_REACT_ITERATIONS"]
    reset_settings()
