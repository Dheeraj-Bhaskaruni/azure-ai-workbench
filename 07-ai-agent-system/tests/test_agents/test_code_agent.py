"""Tests for CodeAgent."""

from __future__ import annotations

import pytest

from src.agents.code import CodeAgent
from src.tools.registry import ToolRegistry


async def test_code_agent_name():
    assert CodeAgent.name == "code_agent"


async def test_code_agent_allowed_tools():
    assert "code_execute" in CodeAgent.allowed_tools
    assert "file_write" in CodeAgent.allowed_tools


async def test_code_agent_system_prompt():
    agent = CodeAgent()
    assert "Code Agent" in agent._agent_system_prompt
    assert "type annotations" in agent._agent_system_prompt.lower() or "type" in agent._agent_system_prompt.lower()


async def test_code_agent_runs(mock_openai_client):
    from src.tools.builtin import CodeExecutorTool

    reg = ToolRegistry()
    reg.register(CodeExecutorTool())

    agent = CodeAgent(tool_registry=reg, openai_client=mock_openai_client)
    response = await agent.run_full("Write a hello world function in Python")
    assert response.success is True
    assert isinstance(response.answer, str)
