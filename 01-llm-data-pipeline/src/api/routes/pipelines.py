"""Pipeline execution and management API routes."""

from datetime import datetime
from uuid import uuid4

from fastapi import APIRouter, HTTPException

from src.api.models import PipelineHistoryResponse, PipelineRunRequest, PipelineStatusResponse

router = APIRouter()
_pipeline_runs: dict[str, PipelineStatusResponse] = {}


@router.post("/run", response_model=PipelineStatusResponse)
async def trigger_pipeline(request: PipelineRunRequest):
    """Trigger a pipeline run."""
    run_id = uuid4().hex[:12]
    status = PipelineStatusResponse(
        run_id=run_id,
        status="running",
        pipeline_type=request.pipeline_type,
        current_step="ingestion",
    )
    _pipeline_runs[run_id] = status
    return status


@router.get("/status/{run_id}", response_model=PipelineStatusResponse)
async def get_pipeline_status(run_id: str):
    """Get pipeline run status."""
    status = _pipeline_runs.get(run_id)
    if not status:
        raise HTTPException(status_code=404, detail=f"Pipeline run '{run_id}' not found")
    return status


@router.get("/history", response_model=PipelineHistoryResponse)
async def get_pipeline_history():
    """Get pipeline execution history."""
    return PipelineHistoryResponse(
        runs=list(_pipeline_runs.values()),
        total=len(_pipeline_runs),
    )


@router.post("/cancel/{run_id}")
async def cancel_pipeline(run_id: str):
    """Cancel a running pipeline."""
    status = _pipeline_runs.get(run_id)
    if not status:
        raise HTTPException(status_code=404, detail=f"Pipeline run '{run_id}' not found")
    status.status = "cancelled"
    return {"message": f"Pipeline run '{run_id}' cancelled"}
