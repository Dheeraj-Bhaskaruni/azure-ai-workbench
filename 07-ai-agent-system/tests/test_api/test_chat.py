"""API tests for /api/v1/chat route."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from src.agents.base import AgentResponse


@pytest.fixture
def client(test_app):
    return test_app


def test_chat_with_direct_agent(client):
    import src.api.main as main_mod

    mock_response = AgentResponse(
        agent_name="research_agent",
        task="What is AI?",
        answer="AI is artificial intelligence.",
        steps=[],
        tool_calls=0,
        success=True,
    )
    main_mod._orchestrator.invoke_agent = AsyncMock(return_value=mock_response)

    response = client.post(
        "/api/v1/chat",
        json={"message": "What is AI?", "agent_name": "research_agent"},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["message"] == "AI is artificial intelligence."
    assert data["agent_name"] == "research_agent"
    assert "conversation_id" in data


def test_chat_returns_conversation_id(client):
    import src.api.main as main_mod

    main_mod._orchestrator.execute_now = AsyncMock(return_value={
        "id": "x", "goal": "hi", "status": "completed",
        "created_at": "2025-01-01T00:00:00+00:00",
        "result": {"answer": "Hello!", "subtask_results": {}, "plan_summary": {}},
        "error": None, "plan": None,
    })

    response = client.post("/api/v1/chat", json={"message": "Hello"})
    assert response.status_code == 200
    data = response.json()
    assert "conversation_id" in data
    conv_id = data["conversation_id"]
    assert len(conv_id) > 0


def test_chat_preserves_conversation_id(client):
    """Sending the same conversation_id should reuse the session."""
    import src.api.main as main_mod

    main_mod._orchestrator.execute_now = AsyncMock(return_value={
        "id": "x", "goal": "second", "status": "completed",
        "created_at": "2025-01-01T00:00:00+00:00",
        "result": {"answer": "Second answer", "subtask_results": {}, "plan_summary": {}},
        "error": None, "plan": None,
    })

    r1 = client.post("/api/v1/chat", json={"message": "First"})
    conv_id = r1.json()["conversation_id"]

    r2 = client.post("/api/v1/chat", json={"message": "Second", "conversation_id": conv_id})
    assert r2.json()["conversation_id"] == conv_id


def test_chat_missing_message(client):
    response = client.post("/api/v1/chat", json={})
    assert response.status_code == 422
