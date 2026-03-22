"""Tests for TaskDecomposer."""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.planning.decomposer import TaskDecomposer
from src.planning.models import Plan


def _mock_client_returning(data: dict) -> AsyncMock:
    """Build a mock OpenAI client that returns a JSON completion."""
    choice = MagicMock()
    choice.message.content = json.dumps(data)
    response = MagicMock()
    response.choices = [choice]
    client = AsyncMock()
    client.chat.completions.create = AsyncMock(return_value=response)
    return client


async def test_decompose_single_task_fallback():
    """When no client is available, returns a single-task plan."""
    decomposer = TaskDecomposer(openai_client=None)
    plan = await decomposer.decompose("Write a Python script")
    assert isinstance(plan, Plan)
    assert len(plan.subtasks) == 1
    assert plan.goal == "Write a Python script"


async def test_decompose_multi_task():
    data = {
        "subtasks": [
            {"id": "t1", "name": "Research", "description": "Find info", "agent_name": "research_agent", "input_data": {}},
            {"id": "t2", "name": "Code", "description": "Write code", "agent_name": "code_agent", "input_data": {}},
        ],
        "dependencies": [
            {"from_task_id": "t1", "to_task_id": "t2", "pass_output": True}
        ],
    }
    client = _mock_client_returning(data)
    decomposer = TaskDecomposer(openai_client=client)
    plan = await decomposer.decompose("Research and implement a solution")
    assert len(plan.subtasks) == 2
    assert len(plan.dependencies) == 1
    assert plan.dependencies[0].pass_output is True


async def test_decompose_invalid_json_fallback():
    """Gracefully falls back to single task when LLM returns invalid JSON."""
    choice = MagicMock()
    choice.message.content = "This is not JSON { broken"
    response = MagicMock()
    response.choices = [choice]
    client = AsyncMock()
    client.chat.completions.create = AsyncMock(return_value=response)

    decomposer = TaskDecomposer(openai_client=client)
    plan = await decomposer.decompose("Any goal")
    assert len(plan.subtasks) == 1


async def test_decompose_llm_exception_fallback():
    """Gracefully falls back when LLM call raises an exception."""
    client = AsyncMock()
    client.chat.completions.create = AsyncMock(side_effect=Exception("API error"))

    decomposer = TaskDecomposer(openai_client=client)
    plan = await decomposer.decompose("Any goal")
    assert len(plan.subtasks) == 1


async def test_plan_structure(plan: Plan = None):
    """Plan correctly handles task ids and dependency lookups."""
    data = {
        "subtasks": [
            {"id": "t1", "name": "A", "description": "Task A", "agent_name": "research_agent", "input_data": {}},
            {"id": "t2", "name": "B", "description": "Task B", "agent_name": "code_agent", "input_data": {}},
            {"id": "t3", "name": "C", "description": "Task C", "agent_name": "reviewer_agent", "input_data": {}},
        ],
        "dependencies": [
            {"from_task_id": "t1", "to_task_id": "t2", "pass_output": False},
            {"from_task_id": "t2", "to_task_id": "t3", "pass_output": True},
        ],
    }
    client = _mock_client_returning(data)
    decomposer = TaskDecomposer(openai_client=client)
    p = await decomposer.decompose("Three step goal")

    assert len(p.ready_tasks()) == 1  # Only t1 has no prerequisites
    assert p.ready_tasks()[0].name == "A"
