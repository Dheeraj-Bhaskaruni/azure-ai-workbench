"""Tests for PlanExecutor."""

from __future__ import annotations

from unittest.mock import AsyncMock

import pytest

from src.agents.registry import AgentRegistry
from src.planning.executor import PlanExecutor
from src.planning.models import ExecutionStatus, Plan, SubTask, TaskDependency


def _make_agent(name: str, result: str = "done", fail: bool = False) -> AsyncMock:
    agent = AsyncMock()
    agent.name = name
    agent.description = f"Mock {name}"
    agent.allowed_tools = []
    if fail:
        agent.run = AsyncMock(side_effect=RuntimeError("Agent failed"))
    else:
        agent.run = AsyncMock(return_value=result)
    return agent


@pytest.fixture
def registry_with_agents():
    reg = AgentRegistry()
    reg.register(_make_agent("research_agent"))
    reg.register(_make_agent("code_agent"))
    return reg


async def test_single_task_execution(registry_with_agents: AgentRegistry):
    task = SubTask(id="t1", name="T1", description="Do something", agent_name="research_agent")
    plan = Plan(goal="single task", subtasks=[task])

    executor = PlanExecutor(agent_registry=registry_with_agents)
    completed = await executor.execute(plan)

    assert completed.status == ExecutionStatus.COMPLETED
    assert task.status == ExecutionStatus.COMPLETED
    assert task.output_data == "done"


async def test_sequential_dependency(registry_with_agents: AgentRegistry):
    t1 = SubTask(id="t1", name="T1", description="First", agent_name="research_agent")
    t2 = SubTask(id="t2", name="T2", description="Second", agent_name="code_agent")
    dep = TaskDependency(from_task_id="t1", to_task_id="t2", pass_output=False)
    plan = Plan(goal="sequential", subtasks=[t1, t2], dependencies=[dep])

    executor = PlanExecutor(agent_registry=registry_with_agents)
    completed = await executor.execute(plan)

    assert completed.status == ExecutionStatus.COMPLETED
    assert t1.status == ExecutionStatus.COMPLETED
    assert t2.status == ExecutionStatus.COMPLETED


async def test_failed_task_skips_dependents():
    reg = AgentRegistry()
    reg.register(_make_agent("failing_agent", fail=True))
    reg.register(_make_agent("code_agent"))

    t1 = SubTask(id="t1", name="T1", description="Fails", agent_name="failing_agent", max_retries=0)
    t2 = SubTask(id="t2", name="T2", description="Dependent", agent_name="code_agent")
    dep = TaskDependency(from_task_id="t1", to_task_id="t2")
    plan = Plan(goal="fail test", subtasks=[t1, t2], dependencies=[dep])

    executor = PlanExecutor(agent_registry=reg)
    completed = await executor.execute(plan)

    assert t1.status == ExecutionStatus.FAILED
    assert t2.status == ExecutionStatus.SKIPPED
    assert completed.status == ExecutionStatus.FAILED


async def test_unknown_agent_fails_task(registry_with_agents: AgentRegistry):
    task = SubTask(id="t1", name="T1", description="X", agent_name="nonexistent_agent")
    plan = Plan(goal="test", subtasks=[task])

    executor = PlanExecutor(agent_registry=registry_with_agents)
    completed = await executor.execute(plan)

    assert task.status == ExecutionStatus.FAILED
    assert "not found" in task.error.lower()


async def test_progress_callback():
    reg = AgentRegistry()
    reg.register(_make_agent("research_agent"))

    events = []
    task = SubTask(id="t1", name="T1", description="X", agent_name="research_agent")
    plan = Plan(goal="callback test", subtasks=[task])

    executor = PlanExecutor(agent_registry=reg, on_progress=events.append)
    await executor.execute(plan)

    event_types = [e["event"] for e in events]
    assert "plan_started" in event_types
    assert "task_started" in event_types
    assert "task_completed" in event_types
    assert "plan_completed" in event_types


async def test_pass_output_to_downstream():
    reg = AgentRegistry()
    upstream = _make_agent("research_agent", result="upstream result")
    downstream = _make_agent("code_agent", result="downstream done")
    reg.register(upstream)
    reg.register(downstream)

    t1 = SubTask(id="t1", name="T1", description="Upstream", agent_name="research_agent")
    t2 = SubTask(id="t2", name="T2", description="Downstream", agent_name="code_agent")
    dep = TaskDependency(from_task_id="t1", to_task_id="t2", pass_output=True)
    plan = Plan(goal="pass output", subtasks=[t1, t2], dependencies=[dep])

    executor = PlanExecutor(agent_registry=reg)
    await executor.execute(plan)

    # Verify downstream received upstream_output in its context
    call_kwargs = downstream.run.call_args
    assert call_kwargs is not None
    context = call_kwargs.kwargs.get("context", {})
    assert context.get("upstream_output") == "upstream result"
