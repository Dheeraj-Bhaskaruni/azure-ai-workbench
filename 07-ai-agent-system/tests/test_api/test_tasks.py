"""API tests for /api/v1/tasks routes."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from fastapi.testclient import TestClient


@pytest.fixture
def client(test_app):
    return test_app


def test_execute_task_success(client, mock_openai_client):
    """POST /api/v1/tasks/execute should return a task result."""
    # Patch the orchestrator's execute_now to return a canned response
    mock_result = {
        "id": "test-id",
        "goal": "test goal",
        "status": "completed",
        "created_at": "2025-01-01T00:00:00+00:00",
        "result": {"answer": "Test answer", "subtask_results": {}, "plan_summary": {}},
        "error": None,
        "plan": None,
    }

    import src.api.main as main_mod

    main_mod._orchestrator.execute_now = AsyncMock(return_value=mock_result)

    response = client.post(
        "/api/v1/tasks/execute",
        json={"goal": "test goal"},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "completed"
    assert data["goal"] == "test goal"


def test_execute_task_missing_goal(client):
    response = client.post("/api/v1/tasks/execute", json={})
    assert response.status_code == 422  # Validation error


def test_get_task_not_found(client):
    response = client.get("/api/v1/tasks/nonexistent-id")
    assert response.status_code == 404


def test_list_tasks_empty(client):
    import src.api.main as main_mod

    main_mod._orchestrator.list_tasks = MagicMock(return_value=[])
    response = client.get("/api/v1/tasks")
    assert response.status_code == 200
    assert response.json() == []


def test_get_task_status_found(client):
    import src.api.main as main_mod

    main_mod._orchestrator.get_task_status = MagicMock(return_value={
        "id": "abc",
        "goal": "test",
        "status": "completed",
        "created_at": "2025-01-01T00:00:00+00:00",
        "result": None,
        "error": None,
        "plan": None,
    })
    response = client.get("/api/v1/tasks/abc")
    assert response.status_code == 200
    assert response.json()["id"] == "abc"
