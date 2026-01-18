"""Evaluation run management API routes."""

from datetime import datetime
from uuid import uuid4

from fastapi import APIRouter, HTTPException

from src.api.models import (
    EvaluationListResponse,
    EvaluationRunRequest,
    EvaluationRunResponse,
    LeaderboardEntry,
    LeaderboardResponse,
)

router = APIRouter()
_runs: dict[str, EvaluationRunResponse] = {}


@router.post("/run", response_model=EvaluationRunResponse)
async def trigger_evaluation(request: EvaluationRunRequest):
    """Trigger an evaluation run."""
    run_id = uuid4().hex[:12]
    run = EvaluationRunResponse(
        run_id=run_id,
        status="running",
        model_name=request.model_name,
    )
    _runs[run_id] = run
    return run


@router.get("/", response_model=EvaluationListResponse)
async def list_evaluations():
    """List all evaluation runs."""
    return EvaluationListResponse(
        evaluations=list(_runs.values()),
        total=len(_runs),
    )


@router.get("/leaderboard", response_model=LeaderboardResponse)
async def get_leaderboard():
    """Get model comparison leaderboard."""
    entries = []
    completed = [r for r in _runs.values() if r.metrics]
    completed.sort(key=lambda r: sum(r.metrics.values()), reverse=True)
    for rank, run in enumerate(completed, 1):
        entries.append(LeaderboardEntry(
            model_name=run.model_name, rank=rank, metrics=run.metrics,
        ))
    metric_names = list(completed[0].metrics.keys()) if completed else []
    return LeaderboardResponse(entries=entries, metric_names=metric_names)


@router.get("/{run_id}", response_model=EvaluationRunResponse)
async def get_evaluation(run_id: str):
    """Get evaluation run details."""
    run = _runs.get(run_id)
    if not run:
        raise HTTPException(status_code=404, detail=f"Evaluation run '{run_id}' not found")
    return run
