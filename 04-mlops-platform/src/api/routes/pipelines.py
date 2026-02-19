"""
CI/CD pipeline API endpoints.
"""
from __future__ import annotations

from fastapi import APIRouter, HTTPException

from src.api.schemas import PipelineCreate, PipelineResponse
from src.cicd.pipeline import PipelineConfig, PipelineOrchestrator, PipelineState

router = APIRouter()

_orchestrator = PipelineOrchestrator()


@router.post("/", response_model=PipelineResponse, status_code=201)
async def create_pipeline(data: PipelineCreate) -> PipelineResponse:
    """Create a new CI/CD pipeline."""
    config = PipelineConfig(
        model_name=data.model_name,
        model_version=data.model_version,
        target_stage=data.target_stage,
        auto_approve=data.auto_approve,
        deployment_strategy=data.deployment_strategy,
    )
    pipeline = _orchestrator.create_pipeline(config)
    return PipelineResponse(
        id=pipeline.id,
        model_name=pipeline.config.model_name,
        model_version=pipeline.config.model_version,
        state=pipeline.state.value,
        steps=[s.model_dump() for s in pipeline.steps],
        created_at=pipeline.created_at,
        error=pipeline.error,
    )


@router.get("/", response_model=list[PipelineResponse])
async def list_pipelines(model_name: str | None = None, state: str | None = None) -> list[PipelineResponse]:
    """List pipelines."""
    ps = PipelineState(state) if state else None
    pipelines = _orchestrator.list_pipelines(model_name=model_name, state=ps)
    return [
        PipelineResponse(
            id=p.id, model_name=p.config.model_name,
            model_version=p.config.model_version, state=p.state.value,
            steps=[s.model_dump() for s in p.steps], created_at=p.created_at,
            error=p.error,
        )
        for p in pipelines
    ]


@router.get("/{pipeline_id}", response_model=PipelineResponse)
async def get_pipeline(pipeline_id: str) -> PipelineResponse:
    """Get a pipeline by ID."""
    pipeline = _orchestrator.get_pipeline(pipeline_id)
    if not pipeline:
        raise HTTPException(status_code=404, detail="Pipeline not found")
    return PipelineResponse(
        id=pipeline.id, model_name=pipeline.config.model_name,
        model_version=pipeline.config.model_version, state=pipeline.state.value,
        steps=[s.model_dump() for s in pipeline.steps],
        created_at=pipeline.created_at, error=pipeline.error,
    )


@router.post("/{pipeline_id}/run", response_model=PipelineResponse)
async def run_pipeline(pipeline_id: str) -> PipelineResponse:
    """Execute a pipeline."""
    try:
        pipeline = _orchestrator.run_pipeline(pipeline_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return PipelineResponse(
        id=pipeline.id, model_name=pipeline.config.model_name,
        model_version=pipeline.config.model_version, state=pipeline.state.value,
        steps=[s.model_dump() for s in pipeline.steps],
        created_at=pipeline.created_at, error=pipeline.error,
    )


@router.post("/{pipeline_id}/retry", response_model=PipelineResponse)
async def retry_pipeline(pipeline_id: str) -> PipelineResponse:
    """Retry a failed pipeline."""
    try:
        pipeline = _orchestrator.retry_pipeline(pipeline_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return PipelineResponse(
        id=pipeline.id, model_name=pipeline.config.model_name,
        model_version=pipeline.config.model_version, state=pipeline.state.value,
        steps=[s.model_dump() for s in pipeline.steps],
        created_at=pipeline.created_at, error=pipeline.error,
    )
