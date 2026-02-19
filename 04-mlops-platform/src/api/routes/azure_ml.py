"""Azure ML API routes — workspace, experiments, models, endpoints."""

from __future__ import annotations

from typing import Any, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from src.config.logging_config import get_logger
from src.config.settings import get_settings

logger = get_logger(__name__)
router = APIRouter(prefix="/azure-ml", tags=["azure-ml"])

# Lazy-init Azure ML services
_workspace_mgr = None
_experiment_tracker = None
_model_registry = None
_endpoint_manager = None
_pipeline_runner = None


def _init_azure_services():
    global _workspace_mgr, _experiment_tracker, _model_registry, _endpoint_manager, _pipeline_runner
    if _workspace_mgr is not None:
        return

    settings = get_settings()
    if not settings.azure_ml_enabled:
        raise HTTPException(status_code=503, detail="Azure ML integration is disabled")

    from src.azure_ml.workspace import AzureMLWorkspaceManager
    from src.azure_ml.experiment_tracker import AzureMLExperimentTracker
    from src.azure_ml.model_registry import AzureMLModelRegistry
    from src.azure_ml.endpoint_manager import AzureMLEndpointManager
    from src.azure_ml.pipeline_runner import AzureMLPipelineRunner

    _workspace_mgr = AzureMLWorkspaceManager(
        subscription_id=settings.azure_ml_subscription_id,
        resource_group=settings.azure_ml_resource_group,
        workspace_name=settings.azure_ml_workspace_name,
        tenant_id=settings.azure_ml_tenant_id,
        client_id=settings.azure_ml_client_id,
        client_secret=settings.azure_ml_client_secret,
    )
    client = _workspace_mgr.client
    _experiment_tracker = AzureMLExperimentTracker(client)
    _model_registry = AzureMLModelRegistry(client)
    _endpoint_manager = AzureMLEndpointManager(client)
    _pipeline_runner = AzureMLPipelineRunner(client)


# ── Request/Response Models ──────────────────────────────────────────

class RegisterModelRequest(BaseModel):
    name: str
    version: str
    path: Optional[str] = None
    description: str = ""
    tags: dict[str, str] = Field(default_factory=dict)

class CreateEndpointRequest(BaseModel):
    name: str
    description: str = ""
    auth_mode: str = "key"
    tags: dict[str, str] = Field(default_factory=dict)

class CreateDeploymentRequest(BaseModel):
    endpoint_name: str
    deployment_name: str
    model_name: str
    model_version: str
    instance_type: str = "Standard_DS2_v2"
    instance_count: int = 1

class UpdateTrafficRequest(BaseModel):
    endpoint_name: str
    traffic: dict[str, int]

class SubmitJobRequest(BaseModel):
    experiment_name: str
    display_name: str
    command: str
    environment_name: str
    environment_version: str = "1"
    compute_name: str = "cpu-cluster"
    tags: dict[str, str] = Field(default_factory=dict)

class EnsureComputeRequest(BaseModel):
    name: str = "cpu-cluster"
    vm_size: str = "Standard_DS3_v2"
    min_instances: int = 0
    max_instances: int = 2


# ── Workspace ────────────────────────────────────────────────────────

@router.get("/workspace")
def get_workspace_info():
    _init_azure_services()
    return _workspace_mgr.get_workspace_info()


@router.get("/workspace/verify")
def verify_workspace():
    _init_azure_services()
    connected = _workspace_mgr.verify_connection()
    return {"connected": connected, "workspace": get_settings().azure_ml_workspace_name}


# ── Experiments / Jobs ───────────────────────────────────────────────

@router.get("/jobs")
def list_jobs(experiment_name: Optional[str] = None, max_results: int = 50):
    _init_azure_services()
    return _experiment_tracker.list_jobs(experiment_name=experiment_name, max_results=max_results)


@router.get("/jobs/{job_name}")
def get_job(job_name: str):
    _init_azure_services()
    return _experiment_tracker.get_job(job_name)


@router.post("/jobs")
def submit_training_job(req: SubmitJobRequest):
    _init_azure_services()
    return _pipeline_runner.submit_training_job(
        experiment_name=req.experiment_name,
        display_name=req.display_name,
        command_str=req.command,
        environment_name=req.environment_name,
        environment_version=req.environment_version,
        compute_name=req.compute_name,
        tags=req.tags,
    )


@router.post("/jobs/{job_name}/cancel")
def cancel_job(job_name: str):
    _init_azure_services()
    success = _experiment_tracker.cancel_job(job_name)
    return {"cancelled": success, "job_name": job_name}


# ── Model Registry ──────────────────────────────────────────────────

@router.get("/models")
def list_models(name: Optional[str] = None):
    _init_azure_services()
    return _model_registry.list_models(name=name)


@router.get("/models/{name}")
def get_model(name: str, version: Optional[str] = None):
    _init_azure_services()
    return _model_registry.get_model(name=name, version=version)


@router.post("/models")
def register_model(req: RegisterModelRequest):
    _init_azure_services()
    return _model_registry.register_model(
        name=req.name,
        version=req.version,
        path=req.path,
        description=req.description,
        tags=req.tags,
    )


@router.post("/models/{name}/{version}/archive")
def archive_model(name: str, version: str):
    _init_azure_services()
    success = _model_registry.archive_model(name=name, version=version)
    return {"archived": success}


# ── Endpoints ────────────────────────────────────────────────────────

@router.get("/endpoints")
def list_endpoints():
    _init_azure_services()
    return _endpoint_manager.list_endpoints()


@router.get("/endpoints/{name}")
def get_endpoint(name: str):
    _init_azure_services()
    return _endpoint_manager.get_endpoint(name)


@router.post("/endpoints")
def create_endpoint(req: CreateEndpointRequest):
    _init_azure_services()
    return _endpoint_manager.create_endpoint(
        name=req.name,
        description=req.description,
        auth_mode=req.auth_mode,
        tags=req.tags,
    )


@router.delete("/endpoints/{name}")
def delete_endpoint(name: str):
    _init_azure_services()
    success = _endpoint_manager.delete_endpoint(name)
    return {"deleted": success}


# ── Deployments ──────────────────────────────────────────────────────

@router.get("/endpoints/{endpoint_name}/deployments")
def list_deployments(endpoint_name: str):
    _init_azure_services()
    return _endpoint_manager.list_deployments(endpoint_name)


@router.post("/deployments")
def create_deployment(req: CreateDeploymentRequest):
    _init_azure_services()
    return _endpoint_manager.create_deployment(
        endpoint_name=req.endpoint_name,
        deployment_name=req.deployment_name,
        model_name=req.model_name,
        model_version=req.model_version,
        instance_type=req.instance_type,
        instance_count=req.instance_count,
    )


@router.post("/endpoints/{endpoint_name}/traffic")
def update_traffic(endpoint_name: str, req: UpdateTrafficRequest):
    _init_azure_services()
    return _endpoint_manager.update_traffic(endpoint_name=endpoint_name, traffic=req.traffic)


@router.delete("/endpoints/{endpoint_name}/deployments/{deployment_name}")
def delete_deployment(endpoint_name: str, deployment_name: str):
    _init_azure_services()
    success = _endpoint_manager.delete_deployment(endpoint_name, deployment_name)
    return {"deleted": success}


# ── Compute ──────────────────────────────────────────────────────────

@router.get("/compute")
def list_computes():
    _init_azure_services()
    return _pipeline_runner.list_computes()


@router.post("/compute")
def ensure_compute(req: EnsureComputeRequest):
    _init_azure_services()
    return _pipeline_runner.ensure_compute(
        name=req.name,
        vm_size=req.vm_size,
        min_instances=req.min_instances,
        max_instances=req.max_instances,
    )
