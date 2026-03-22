"""Tests for PlanOptimizer."""

from __future__ import annotations

import pytest

from src.planning.models import ExecutionStatus, Plan, SubTask
from src.planning.optimizer import PlanOptimizer


def _completed_task(agent: str, duration: float = 1.0) -> SubTask:
    t = SubTask(name="T", description="d", agent_name=agent)
    t.status = ExecutionStatus.COMPLETED
    from datetime import datetime, timezone, timedelta

    t.started_at = datetime.now(timezone.utc)
    t.completed_at = t.started_at + timedelta(seconds=duration)
    return t


def _failed_task(agent: str) -> SubTask:
    t = SubTask(name="T", description="d", agent_name=agent)
    t.status = ExecutionStatus.FAILED
    t.error = "Simulated failure"
    return t


@pytest.fixture
def optimizer():
    return PlanOptimizer()


def test_initial_success_rate(optimizer: PlanOptimizer):
    # Unknown agent defaults to 1.0
    assert optimizer.agent_success_rate("unknown_agent") == 1.0


def test_record_successful_plan(optimizer: PlanOptimizer):
    plan = Plan(goal="test", subtasks=[_completed_task("research_agent")])
    optimizer.record_plan(plan)
    assert optimizer.agent_success_rate("research_agent") == 1.0


def test_record_failed_plan(optimizer: PlanOptimizer):
    plan = Plan(goal="test", subtasks=[_failed_task("code_agent")])
    optimizer.record_plan(plan)
    assert optimizer.agent_success_rate("code_agent") == 0.0


def test_mixed_success_failure(optimizer: PlanOptimizer):
    plan = Plan(
        goal="test",
        subtasks=[
            _completed_task("research_agent"),
            _failed_task("research_agent"),
        ],
    )
    optimizer.record_plan(plan)
    assert optimizer.agent_success_rate("research_agent") == pytest.approx(0.5)


def test_recommend_agent(optimizer: PlanOptimizer):
    """Should recommend the agent with the highest success rate."""
    plan_good = Plan(goal="g", subtasks=[_completed_task("good_agent")])
    plan_bad = Plan(goal="b", subtasks=[_failed_task("bad_agent")])
    optimizer.record_plan(plan_good)
    optimizer.record_plan(plan_bad)

    best = optimizer.recommend_agent(["good_agent", "bad_agent"])
    assert best == "good_agent"


def test_optimise_reassigns_failing_agent(optimizer: PlanOptimizer):
    """Agents with <50% success rate should be reassigned to orchestrator."""
    # Drive success rate below 0.5
    for _ in range(3):
        plan = Plan(goal="g", subtasks=[_failed_task("unreliable_agent")])
        optimizer.record_plan(plan)

    pending_task = SubTask(name="P", description="d", agent_name="unreliable_agent")
    plan = Plan(goal="optimise test", subtasks=[pending_task])
    optimised = optimizer.optimise(plan)

    assert optimised.subtasks[0].agent_name == "orchestrator"


def test_optimise_does_not_reassign_good_agent(optimizer: PlanOptimizer):
    plan_success = Plan(goal="g", subtasks=[_completed_task("reliable_agent")])
    optimizer.record_plan(plan_success)

    pending_task = SubTask(name="P", description="d", agent_name="reliable_agent")
    plan = Plan(goal="optimise test", subtasks=[pending_task])
    optimised = optimizer.optimise(plan)

    assert optimised.subtasks[0].agent_name == "reliable_agent"


def test_stats_report(optimizer: PlanOptimizer):
    plan = Plan(goal="g", subtasks=[_completed_task("agent_a", duration=2.0)])
    optimizer.record_plan(plan)

    report = optimizer.stats_report()
    assert "agent_a" in report
    assert report["agent_a"]["success_rate"] == 1.0
    assert report["agent_a"]["avg_duration_seconds"] == pytest.approx(2.0, abs=0.1)
