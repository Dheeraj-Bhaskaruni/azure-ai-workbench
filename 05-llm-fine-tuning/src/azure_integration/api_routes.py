"""Azure API routes for the fine-tuning pipeline."""

from __future__ import annotations

import os
from typing import Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

router = APIRouter(prefix="/azure", tags=["azure"])


# ── Lazy clients ─────────────────────────────────────────────────

_training_mgr = None
_model_registry = None


def _get_training_manager():
    global _training_mgr
    if _training_mgr is not None:
        return _training_mgr

    sub = os.getenv("AZURE_ML_SUBSCRIPTION_ID")
    if not sub:
        raise HTTPException(status_code=503, detail="Azure ML not configured")

    from src.azure_integration.ml_compute import AzureMLTrainingManager
    _training_mgr = AzureMLTrainingManager()
    return _training_mgr


def _get_model_registry():
    global _model_registry
    if _model_registry is not None:
        return _model_registry

    sub = os.getenv("AZURE_ML_SUBSCRIPTION_ID")
    if not sub:
        raise HTTPException(status_code=503, detail="Azure ML not configured")

    from src.azure_integration.model_registry import AzureModelRegistry
    _model_registry = AzureModelRegistry()
    return _model_registry


# ── Request Models ───────────────────────────────────────────────

class SubmitJobRequest(BaseModel):
    config_path: str = Field(description="Path to training YAML config")
    compute_name: str = "gpu-finetune"
    experiment_name: str = "llm-fine-tuning"
    display_name: Optional[str] = None


class CreateComputeRequest(BaseModel):
    name: str = "gpu-finetune"
    vm_size: str = "Standard_NC6s_v3"
    min_instances: int = 0
    max_instances: int = 1


class RegisterModelRequest(BaseModel):
    name: str
    model_path: str
    description: str = ""
    base_model: str = ""
    training_strategy: str = ""
    dataset: str = ""


class DeployRequest(BaseModel):
    model_name: str
    model_version: str
    endpoint_name: str
    instance_type: str = "Standard_DS3_v2"
    instance_count: int = 1


# ── Training Routes ──────────────────────────────────────────────

@router.post("/submit-training")
def submit_training(req: SubmitJobRequest):
    """Submit a fine-tuning job to Azure ML Compute."""
    mgr = _get_training_manager()
    return mgr.submit_training_job(
        config_path=req.config_path,
        compute_name=req.compute_name,
        experiment_name=req.experiment_name,
        display_name=req.display_name,
    )


@router.get("/job/{job_name}/status")
def get_job_status(job_name: str):
    """Check the status of a training job."""
    mgr = _get_training_manager()
    return mgr.get_job_status(job_name)


@router.get("/jobs")
def list_jobs(experiment_name: Optional[str] = None, max_results: int = 20):
    """List recent training jobs."""
    mgr = _get_training_manager()
    return mgr.list_jobs(experiment_name=experiment_name, max_results=max_results)


@router.post("/compute")
def create_compute(req: CreateComputeRequest):
    """Create or get a GPU compute cluster."""
    mgr = _get_training_manager()
    return mgr.get_or_create_compute(
        name=req.name,
        vm_size=req.vm_size,
        min_instances=req.min_instances,
        max_instances=req.max_instances,
    )


@router.get("/compute")
def list_compute():
    """List available compute clusters."""
    mgr = _get_training_manager()
    return mgr.list_compute()


# ── Model Registry Routes ────────────────────────────────────────

@router.post("/register-model")
def register_model(req: RegisterModelRequest):
    """Register a fine-tuned model in Azure ML."""
    registry = _get_model_registry()
    return registry.register_model(
        name=req.name,
        model_path=req.model_path,
        description=req.description,
        base_model=req.base_model,
        training_strategy=req.training_strategy,
        dataset=req.dataset,
    )


@router.get("/models")
def list_models(name: Optional[str] = None):
    """List models in Azure ML registry."""
    registry = _get_model_registry()
    return registry.list_models(name=name)


@router.post("/deploy")
def deploy_model(req: DeployRequest):
    """Deploy a model to a managed online endpoint."""
    registry = _get_model_registry()
    return registry.deploy_to_endpoint(
        model_name=req.model_name,
        model_version=req.model_version,
        endpoint_name=req.endpoint_name,
        instance_type=req.instance_type,
        instance_count=req.instance_count,
    )


# ── Status ───────────────────────────────────────────────────────

@router.get("/status")
def azure_status():
    """Check Azure ML connectivity."""
    try:
        mgr = _get_training_manager()
        info = mgr.client.workspaces.get(mgr._workspace_name)
        return {
            "status": "connected",
            "workspace": info.name,
            "location": info.location,
            "resource_group": mgr._resource_group,
        }
    except Exception as e:
        return {"status": "disconnected", "error": str(e)}
