"""
Experiment tracking API endpoints.
"""
from __future__ import annotations

from fastapi import APIRouter, HTTPException

from src.api.schemas import (
    ExperimentCreate,
    ExperimentResponse,
    MetricLog,
    ParamLog,
    RunCreate,
    RunResponse,
)
from src.tracking.models import Experiment, Run

router = APIRouter()

# In-memory store (replace with tracker backend in production)
_experiments: dict[str, Experiment] = {}
_runs: dict[str, Run] = {}


@router.post("/", response_model=ExperimentResponse, status_code=201)
async def create_experiment(data: ExperimentCreate) -> ExperimentResponse:
    """Create a new experiment."""
    exp = Experiment(name=data.name, description=data.description, tags=data.tags)
    _experiments[exp.id] = exp
    return ExperimentResponse(
        id=exp.id,
        name=exp.name,
        description=exp.description,
        tags=exp.tags,
        num_runs=0,
        created_at=exp.created_at,
        updated_at=exp.updated_at,
    )


@router.get("/", response_model=list[ExperimentResponse])
async def list_experiments() -> list[ExperimentResponse]:
    """List all experiments."""
    return [
        ExperimentResponse(
            id=e.id, name=e.name, description=e.description, tags=e.tags,
            num_runs=len(e.runs), created_at=e.created_at, updated_at=e.updated_at,
        )
        for e in _experiments.values()
    ]


@router.get("/{experiment_id}", response_model=ExperimentResponse)
async def get_experiment(experiment_id: str) -> ExperimentResponse:
    """Get an experiment by ID."""
    exp = _experiments.get(experiment_id)
    if not exp:
        raise HTTPException(status_code=404, detail="Experiment not found")
    return ExperimentResponse(
        id=exp.id, name=exp.name, description=exp.description, tags=exp.tags,
        num_runs=len(exp.runs), created_at=exp.created_at, updated_at=exp.updated_at,
    )


@router.delete("/{experiment_id}", status_code=204)
async def delete_experiment(experiment_id: str) -> None:
    """Delete an experiment."""
    if experiment_id not in _experiments:
        raise HTTPException(status_code=404, detail="Experiment not found")
    del _experiments[experiment_id]


@router.post("/runs", response_model=RunResponse, status_code=201)
async def create_run(data: RunCreate) -> RunResponse:
    """Start a new run within an experiment."""
    exp = _experiments.get(data.experiment_id)
    if not exp:
        raise HTTPException(status_code=404, detail="Experiment not found")

    run = exp.create_run(name=data.name, **data.tags)
    run.start()
    _runs[run.id] = run

    return RunResponse(
        id=run.id, experiment_id=run.experiment_id, name=run.name,
        status=run.status.value, parameters=run.parameters,
        metrics=run.get_metric_summary(), tags=run.tags,
        start_time=run.start_time, end_time=run.end_time,
        duration_seconds=run.duration_seconds,
    )


@router.get("/runs/{run_id}", response_model=RunResponse)
async def get_run(run_id: str) -> RunResponse:
    """Get a run by ID."""
    run = _runs.get(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found")
    return RunResponse(
        id=run.id, experiment_id=run.experiment_id, name=run.name,
        status=run.status.value, parameters=run.parameters,
        metrics=run.get_metric_summary(), tags=run.tags,
        start_time=run.start_time, end_time=run.end_time,
        duration_seconds=run.duration_seconds,
    )


@router.post("/runs/{run_id}/metrics")
async def log_metric(run_id: str, data: MetricLog) -> dict[str, str]:
    """Log a metric for a run."""
    run = _runs.get(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found")
    run.log_metric(data.name, data.value, data.step)
    return {"status": "ok"}


@router.post("/runs/{run_id}/params")
async def log_param(run_id: str, data: ParamLog) -> dict[str, str]:
    """Log a parameter for a run."""
    run = _runs.get(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found")
    run.log_param(data.key, data.value)
    return {"status": "ok"}


@router.post("/runs/{run_id}/end")
async def end_run(run_id: str, status: str = "completed") -> RunResponse:
    """End a run."""
    run = _runs.get(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found")

    if status == "completed":
        run.complete()
    else:
        run.fail(error=status)

    return RunResponse(
        id=run.id, experiment_id=run.experiment_id, name=run.name,
        status=run.status.value, parameters=run.parameters,
        metrics=run.get_metric_summary(), tags=run.tags,
        start_time=run.start_time, end_time=run.end_time,
        duration_seconds=run.duration_seconds,
    )
