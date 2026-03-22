"""Tests for the multi-agent Orchestrator."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from src.agents.orchestrator import Orchestrator
from src.agents.registry import AgentRegistry
from src.planning.models import ExecutionStatus, Plan, SubTask
from src.tools.registry import ToolRegistry


def _mock_agent(name: str, result: str = "agent output") -> AsyncMock:
    agent = AsyncMock()
    agent.name = name
    agent.description = f"Mock {name}"
    agent.allowed_tools = []
    agent.run = AsyncMock(return_value=result)

    from src.agents.base import AgentResponse

    full_response = AgentResponse(
        agent_name=name, task="test", answer=result, success=True
    )
    agent.run_full = AsyncMock(return_value=full_response)
    return agent


@pytest.fixture
def orchestrator(tool_registry: ToolRegistry):
    reg = AgentRegistry()
    for name in ["research_agent", "code_agent", "data_agent", "reviewer_agent"]:
        reg.register(_mock_agent(name))

    from src.planning.decomposer import TaskDecomposer

    decomposer_client = AsyncMock()
    import json

    choice = MagicMock()
    choice.message.content = json.dumps({
        "subtasks": [
            {"id": "t1", "name": "Research", "description": "Find info",
             "agent_name": "research_agent", "input_data": {}},
        ],
        "dependencies": [],
    })
    response = MagicMock()
    response.choices = [choice]
    decomposer_client.chat.completions.create = AsyncMock(return_value=response)

    orch = Orchestrator(
        agent_registry=reg,
        tool_registry=tool_registry,
        openai_client=decomposer_client,
    )
    return orch


async def test_execute_now_returns_result(orchestrator: Orchestrator):
    result = await orchestrator.execute_now("Research topic X")
    assert result["status"] in ("completed", "partial", "failed")


async def test_submit_task_returns_task_id(orchestrator: Orchestrator):
    import asyncio

    task_id = await orchestrator.submit_task("Some goal")
    assert isinstance(task_id, str)
    assert len(task_id) > 0
    # Allow background task to run
    await asyncio.sleep(0.1)


async def test_get_task_status_returns_none_for_unknown(orchestrator: Orchestrator):
    status = orchestrator.get_task_status("nonexistent-id")
    assert status is None


async def test_invoke_agent_directly(orchestrator: Orchestrator):
    response = await orchestrator.invoke_agent("research_agent", "Find info about AI")
    assert response.agent_name == "research_agent"
    assert response.success is True


async def test_invoke_nonexistent_agent_raises(orchestrator: Orchestrator):
    with pytest.raises(ValueError, match="not found"):
        await orchestrator.invoke_agent("ghost_agent", "task")


async def test_list_tasks(orchestrator: Orchestrator):
    import asyncio

    await orchestrator.submit_task("task 1")
    await orchestrator.submit_task("task 2")
    await asyncio.sleep(0.05)
    tasks = orchestrator.list_tasks()
    assert len(tasks) >= 2


async def test_progress_callback_called(orchestrator: Orchestrator):
    events = []

    result = await orchestrator.execute_now("Test goal", on_progress=events.append)
    assert any(e["event"] == "task_started" for e in events)
