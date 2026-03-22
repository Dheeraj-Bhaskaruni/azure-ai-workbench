"""API tests for /api/v1/agents routes."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from src.agents.base import AgentResponse


@pytest.fixture
def client(test_app):
    return test_app


def test_list_agents(client):
    import src.api.main as main_mod

    main_mod._orchestrator._agents.agent_capabilities = MagicMock(return_value=[
        {"name": "research_agent", "description": "Searches web", "allowed_tools": ["web_search"]},
        {"name": "code_agent", "description": "Writes code", "allowed_tools": ["code_execute"]},
    ])
    response = client.get("/api/v1/agents")
    assert response.status_code == 200
    agents = response.json()
    assert isinstance(agents, list)
    assert len(agents) == 2
    assert agents[0]["name"] == "research_agent"


def test_invoke_agent_success(client):
    import src.api.main as main_mod

    mock_response = AgentResponse(
        agent_name="research_agent",
        task="Find info",
        answer="Here is the info.",
        steps=[],
        tool_calls=0,
        success=True,
    )
    main_mod._orchestrator.invoke_agent = AsyncMock(return_value=mock_response)

    response = client.post(
        "/api/v1/agents/research_agent/invoke",
        json={"task": "Find info"},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["answer"] == "Here is the info."
    assert data["success"] is True


def test_invoke_agent_not_found(client):
    import src.api.main as main_mod

    main_mod._orchestrator.invoke_agent = AsyncMock(
        side_effect=ValueError("Agent 'ghost' not found in registry")
    )
    response = client.post(
        "/api/v1/agents/ghost/invoke",
        json={"task": "Anything"},
    )
    assert response.status_code == 404


def test_invoke_agent_missing_task(client):
    response = client.post("/api/v1/agents/research_agent/invoke", json={})
    assert response.status_code == 422
