"""
Model registry API endpoints.
"""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException

from src.api.schemas import (
    ApprovalSubmit,
    ModelCreate,
    ModelResponse,
    ModelVersionCreate,
    ModelVersionResponse,
    StageTransition,
)
from src.registry.registry import ModelRegistry

router = APIRouter()

# Shared registry instance
_registry: ModelRegistry | None = None


def get_registry() -> ModelRegistry:
    global _registry
    if _registry is None:
        _registry = ModelRegistry("sqlite:///./mlops.db")
    return _registry


@router.post("/", response_model=ModelResponse, status_code=201)
async def register_model(data: ModelCreate, registry: ModelRegistry = Depends(get_registry)) -> ModelResponse:
    """Register a new model."""
    model = registry.register_model(
        name=data.name, description=data.description,
        owner=data.owner, tags=data.tags,
    )
    return ModelResponse(
        id=model.id, name=model.name, description=model.description,
        owner=model.owner, tags=model.tags or {}, created_at=model.created_at,
    )


@router.get("/", response_model=list[ModelResponse])
async def list_models(owner: str | None = None, registry: ModelRegistry = Depends(get_registry)) -> list[ModelResponse]:
    """List all registered models."""
    models = registry.list_models(owner=owner)
    return [
        ModelResponse(
            id=m.id, name=m.name, description=m.description or "",
            owner=m.owner, tags=m.tags or {}, created_at=m.created_at,
        )
        for m in models
    ]


@router.get("/{model_name}", response_model=ModelResponse)
async def get_model(model_name: str, registry: ModelRegistry = Depends(get_registry)) -> ModelResponse:
    """Get a model by name."""
    model = registry.get_model(model_name)
    if not model:
        raise HTTPException(status_code=404, detail="Model not found")
    return ModelResponse(
        id=model.id, name=model.name, description=model.description or "",
        owner=model.owner, tags=model.tags or {}, created_at=model.created_at,
    )


@router.delete("/{model_name}", status_code=204)
async def delete_model(model_name: str, registry: ModelRegistry = Depends(get_registry)) -> None:
    """Delete a model and all its versions."""
    if not registry.delete_model(model_name):
        raise HTTPException(status_code=404, detail="Model not found")


@router.post("/versions", response_model=ModelVersionResponse, status_code=201)
async def create_version(data: ModelVersionCreate, registry: ModelRegistry = Depends(get_registry)) -> ModelVersionResponse:
    """Create a new model version."""
    version = registry.create_version(
        model_name=data.model_name, version=data.version,
        artifact_path=data.artifact_path, framework=data.framework,
        run_id=data.run_id, experiment_id=data.experiment_id,
        metrics=data.metrics, parameters=data.parameters,
        tags=data.tags, created_by=data.created_by,
        description=data.description,
    )
    return ModelVersionResponse(
        id=version.id, model_name=version.model_name, version=version.version,
        stage=version.stage, description=version.description or "",
        framework=version.framework or "", metrics=version.metrics or {},
        approval_status=version.approval_status or "pending",
        created_at=version.created_at,
    )


@router.get("/{model_name}/versions", response_model=list[ModelVersionResponse])
async def list_versions(model_name: str, stage: str | None = None, registry: ModelRegistry = Depends(get_registry)) -> list[ModelVersionResponse]:
    """List versions of a model."""
    versions = registry.list_versions(model_name, stage=stage)
    return [
        ModelVersionResponse(
            id=v.id, model_name=v.model_name, version=v.version,
            stage=v.stage or "none", description=v.description or "",
            framework=v.framework or "", metrics=v.metrics or {},
            approval_status=v.approval_status or "pending",
            created_at=v.created_at,
        )
        for v in versions
    ]


@router.put("/{model_name}/versions/{version}/stage")
async def transition_stage(
    model_name: str,
    version: str,
    data: StageTransition,
    registry: ModelRegistry = Depends(get_registry),
) -> ModelVersionResponse:
    """Transition a model version to a new stage."""
    try:
        record = registry.transition_stage(model_name, version, data.stage)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    if not record:
        raise HTTPException(status_code=404, detail="Model version not found")
    return ModelVersionResponse(
        id=record.id, model_name=record.model_name, version=record.version,
        stage=record.stage, description=record.description or "",
        framework=record.framework or "", metrics=record.metrics or {},
        approval_status=record.approval_status or "pending",
        created_at=record.created_at,
    )


@router.post("/{model_name}/versions/{version}/approve")
async def submit_approval(
    model_name: str,
    version: str,
    data: ApprovalSubmit,
    registry: ModelRegistry = Depends(get_registry),
) -> dict[str, str]:
    """Submit approval for a model version."""
    record = registry.update_approval(model_name, version, data.approver, data.decision == "approve")
    if not record:
        raise HTTPException(status_code=404, detail="Model version not found")
    return {"status": record.approval_status or "pending", "approved_by": str(record.approved_by)}
