"""Tests for ResearchAgent."""

from __future__ import annotations

import pytest

from src.agents.research import ResearchAgent
from src.tools.registry import ToolRegistry
from tests.conftest import make_chat_completion


async def test_research_agent_has_correct_name():
    agent = ResearchAgent()
    assert agent.name == "research_agent"


async def test_research_agent_allowed_tools():
    agent = ResearchAgent()
    assert "web_search" in agent.allowed_tools
    assert "http_request" in agent.allowed_tools
    assert "calculator" in agent.allowed_tools


async def test_research_agent_runs_with_mock_llm(mock_openai_client):
    from src.tools.builtin import WebSearchTool

    reg = ToolRegistry()
    reg.register(WebSearchTool())

    agent = ResearchAgent(tool_registry=reg, openai_client=mock_openai_client)
    response = await agent.run_full("What is RAG in AI?")
    assert response.agent_name == "research_agent"
    assert response.success is True


def test_research_agent_system_prompt():
    agent = ResearchAgent()
    prompt = agent._agent_system_prompt
    assert "Research Agent" in prompt
    assert "web" in prompt.lower() or "search" in prompt.lower()
