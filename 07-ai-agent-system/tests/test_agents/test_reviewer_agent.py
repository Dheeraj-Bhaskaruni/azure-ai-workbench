"""Tests for ReviewerAgent."""

from __future__ import annotations

import pytest

from src.agents.reviewer import ReviewerAgent
from src.tools.registry import ToolRegistry


def test_reviewer_agent_name():
    assert ReviewerAgent.name == "reviewer_agent"


def test_reviewer_agent_allowed_tools():
    assert "code_execute" in ReviewerAgent.allowed_tools
    assert "web_search" in ReviewerAgent.allowed_tools


def test_reviewer_agent_system_prompt():
    agent = ReviewerAgent()
    prompt = agent._agent_system_prompt
    assert "Reviewer Agent" in prompt
    assert "CRITICAL" in prompt or "severity" in prompt.lower()


async def test_reviewer_agent_runs(mock_openai_client):
    from src.tools.builtin import WebSearchTool

    reg = ToolRegistry()
    reg.register(WebSearchTool())

    agent = ReviewerAgent(tool_registry=reg, openai_client=mock_openai_client)
    code = "def add(a, b): return a + b"
    response = await agent.run_full(f"Review this Python code:\n{code}")
    assert isinstance(response.answer, str)
    assert response.success is True
