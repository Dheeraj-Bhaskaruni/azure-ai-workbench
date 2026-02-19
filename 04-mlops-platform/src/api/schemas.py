"""
Pydantic request/response schemas for the API.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Optional

from pydantic import BaseModel, Field


# ---- Experiment Schemas ----

class ExperimentCreate(BaseModel):
    name: str
    description: str = ""
    tags: dict[str, str] = Field(default_factory=dict)


class ExperimentResponse(BaseModel):
    id: str
    name: str
    description: str
    tags: dict[str, str]
    num_runs: int = 0
    created_at: datetime
    updated_at: datetime


class RunCreate(BaseModel):
    experiment_id: str
    name: str = ""
    tags: dict[str, str] = Field(default_factory=dict)


class RunResponse(BaseModel):
    id: str
    experiment_id: str
    name: str
    status: str
    parameters: dict[str, Any] = Field(default_factory=dict)
    metrics: dict[str, float] = Field(default_factory=dict)
    tags: dict[str, str] = Field(default_factory=dict)
    start_time: Optional[datetime] = None
    end_time: Optional[datetime] = None
    duration_seconds: Optional[float] = None


class MetricLog(BaseModel):
    name: str
    value: float
    step: int = 0


class ParamLog(BaseModel):
    key: str
    value: Any


# ---- Model Registry Schemas ----

class ModelCreate(BaseModel):
    name: str
    description: str = ""
    owner: Optional[str] = None
    tags: dict[str, str] = Field(default_factory=dict)


class ModelResponse(BaseModel):
    id: int
    name: str
    description: str
    owner: Optional[str]
    tags: dict[str, str]
    created_at: datetime


class ModelVersionCreate(BaseModel):
    model_name: str
    version: str
    artifact_path: str = ""
    framework: str = ""
    run_id: Optional[str] = None
    experiment_id: Optional[str] = None
    metrics: dict[str, float] = Field(default_factory=dict)
    parameters: dict[str, Any] = Field(default_factory=dict)
    tags: dict[str, str] = Field(default_factory=dict)
    description: str = ""
    created_by: Optional[str] = None


class ModelVersionResponse(BaseModel):
    id: int
    model_name: str
    version: str
    stage: str
    description: str
    framework: str
    metrics: dict[str, float]
    approval_status: str
    created_at: datetime


class StageTransition(BaseModel):
    stage: str  # none, staging, production, archived


class ApprovalSubmit(BaseModel):
    approver: str
    decision: str  # approve, reject
    comment: str = ""


# ---- Pipeline Schemas ----

class PipelineCreate(BaseModel):
    model_name: str
    model_version: str
    target_stage: str = "production"
    auto_approve: bool = False
    deployment_strategy: str = "blue_green"


class PipelineResponse(BaseModel):
    id: str
    model_name: str
    model_version: str
    state: str
    steps: list[dict[str, Any]] = Field(default_factory=list)
    created_at: datetime
    error: Optional[str] = None


# ---- Monitoring Schemas ----

class PredictionLog(BaseModel):
    model_name: str
    model_version: str
    input_data: dict[str, Any] = Field(default_factory=dict)
    output: Any = None
    latency_ms: float = 0.0
    error: Optional[str] = None


class MetricsResponse(BaseModel):
    model_name: str
    model_version: str
    request_count: int
    error_rate: float
    latency_p50_ms: float
    latency_p95_ms: float
    latency_p99_ms: float
    throughput_rps: float


class AlertResponse(BaseModel):
    id: str
    title: str
    severity: str
    status: str
    model_name: str
    count: int
    first_seen: datetime
    last_seen: datetime


class DriftResponse(BaseModel):
    has_drift: bool
    drifted_features: list[str]
    total_features: int
    details: list[dict[str, Any]] = Field(default_factory=list)


# ---- Dataset Schemas ----

class DatasetCreate(BaseModel):
    name: str
    version: str
    path: str
    format: str = "parquet"
    description: str = ""
    schema: dict[str, str] = Field(default_factory=dict)
    tags: dict[str, str] = Field(default_factory=dict)


class DatasetResponse(BaseModel):
    id: str
    name: str
    version: str
    description: str
    format: str
    size_bytes: int
    num_rows: int
    created_at: datetime


# ---- Common ----

class HealthResponse(BaseModel):
    status: str = "healthy"
    version: str = "0.1.0"
    environment: str = "development"


class ErrorResponse(BaseModel):
    detail: str
    error_code: str = ""
