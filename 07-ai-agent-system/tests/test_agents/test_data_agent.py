"""Tests for DataAgent."""

from __future__ import annotations

import pytest

from src.agents.data import DataAgent
from src.tools.registry import ToolRegistry


def test_data_agent_name():
    assert DataAgent.name == "data_agent"


def test_data_agent_allowed_tools():
    assert "code_execute" in DataAgent.allowed_tools
    assert "calculator" in DataAgent.allowed_tools


def test_data_agent_system_prompt():
    agent = DataAgent()
    prompt = agent._agent_system_prompt
    assert "Data Agent" in prompt
    assert "pandas" in prompt.lower() or "statistical" in prompt.lower()


async def test_data_agent_runs(mock_openai_client):
    from src.tools.builtin import CalculatorTool, CodeExecutorTool

    reg = ToolRegistry()
    reg.register(CalculatorTool())
    reg.register(CodeExecutorTool())

    agent = DataAgent(tool_registry=reg, openai_client=mock_openai_client)
    response = await agent.run_full("Calculate the mean of [1, 2, 3, 4, 5]")
    assert isinstance(response.answer, str)
