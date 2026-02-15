"""
Domain models for experiment tracking.
"""
from __future__ import annotations

import uuid
from datetime import datetime
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field


class RunStatus(str, Enum):
    CREATED = "created"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class ArtifactType(str, Enum):
    MODEL = "model"
    DATASET = "dataset"
    PLOT = "plot"
    CONFIG = "config"
    LOG = "log"
    OTHER = "other"


class ModelStage(str, Enum):
    NONE = "none"
    STAGING = "staging"
    PRODUCTION = "production"
    ARCHIVED = "archived"


class Metric(BaseModel):
    """A single metric data point."""
    name: str
    value: float
    step: int = 0
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    tags: dict[str, str] = Field(default_factory=dict)


class MetricHistory(BaseModel):
    """Full history of a metric across steps."""
    name: str
    values: list[float] = Field(default_factory=list)
    steps: list[int] = Field(default_factory=list)
    timestamps: list[datetime] = Field(default_factory=list)

    def append(self, value: float, step: int) -> None:
        self.values.append(value)
        self.steps.append(step)
        self.timestamps.append(datetime.utcnow())

    @property
    def best(self) -> float | None:
        return min(self.values) if self.values else None

    @property
    def latest(self) -> float | None:
        return self.values[-1] if self.values else None


class Artifact(BaseModel):
    """A tracked artifact (model file, dataset, plot, etc.)."""
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    name: str
    artifact_type: ArtifactType = ArtifactType.OTHER
    path: str
    size_bytes: int = 0
    hash: Optional[str] = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=datetime.utcnow)


class Run(BaseModel):
    """A single experiment run."""
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    experiment_id: str
    name: str = ""
    status: RunStatus = RunStatus.CREATED
    parameters: dict[str, Any] = Field(default_factory=dict)
    metrics: dict[str, MetricHistory] = Field(default_factory=dict)
    tags: dict[str, str] = Field(default_factory=dict)
    artifacts: list[Artifact] = Field(default_factory=list)
    start_time: Optional[datetime] = None
    end_time: Optional[datetime] = None
    error_message: Optional[str] = None
    git_commit: Optional[str] = None
    git_branch: Optional[str] = None

    def log_metric(self, name: str, value: float, step: int = 0) -> None:
        if name not in self.metrics:
            self.metrics[name] = MetricHistory(name=name)
        self.metrics[name].append(value, step)

    def log_param(self, key: str, value: Any) -> None:
        self.parameters[key] = value

    def log_params(self, params: dict[str, Any]) -> None:
        self.parameters.update(params)

    def add_artifact(self, artifact: Artifact) -> None:
        self.artifacts.append(artifact)

    def start(self) -> None:
        self.status = RunStatus.RUNNING
        self.start_time = datetime.utcnow()

    def complete(self) -> None:
        self.status = RunStatus.COMPLETED
        self.end_time = datetime.utcnow()

    def fail(self, error: str) -> None:
        self.status = RunStatus.FAILED
        self.end_time = datetime.utcnow()
        self.error_message = error

    @property
    def duration_seconds(self) -> float | None:
        if self.start_time and self.end_time:
            return (self.end_time - self.start_time).total_seconds()
        return None

    def get_metric_summary(self) -> dict[str, float | None]:
        return {name: hist.latest for name, hist in self.metrics.items()}


class Experiment(BaseModel):
    """A collection of runs exploring a hypothesis."""
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    name: str
    description: str = ""
    tags: dict[str, str] = Field(default_factory=dict)
    runs: list[Run] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)
    owner: Optional[str] = None

    def create_run(self, name: str = "", **tags: str) -> Run:
        run = Run(experiment_id=self.id, name=name, tags=tags)
        self.runs.append(run)
        self.updated_at = datetime.utcnow()
        return run

    def get_best_run(self, metric: str, minimize: bool = True) -> Run | None:
        scored: list[tuple[float, Run]] = []
        for run in self.runs:
            if run.status == RunStatus.COMPLETED and metric in run.metrics:
                val = run.metrics[metric].latest
                if val is not None:
                    scored.append((val, run))
        if not scored:
            return None
        scored.sort(key=lambda x: x[0], reverse=not minimize)
        return scored[0][1]

    @property
    def completed_runs(self) -> list[Run]:
        return [r for r in self.runs if r.status == RunStatus.COMPLETED]


class ModelVersion(BaseModel):
    """A versioned model in the registry."""
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    model_name: str
    version: str  # Semantic version string
    run_id: Optional[str] = None
    experiment_id: Optional[str] = None
    stage: ModelStage = ModelStage.NONE
    description: str = ""
    artifact_path: str = ""
    framework: str = ""  # pytorch, tensorflow, sklearn, etc.
    metrics: dict[str, float] = Field(default_factory=dict)
    parameters: dict[str, Any] = Field(default_factory=dict)
    tags: dict[str, str] = Field(default_factory=dict)
    input_schema: Optional[dict[str, Any]] = None
    output_schema: Optional[dict[str, Any]] = None
    created_at: datetime = Field(default_factory=datetime.utcnow)
    created_by: Optional[str] = None
    approved_by: list[str] = Field(default_factory=list)
    approval_status: str = "pending"  # pending, approved, rejected
    lineage: dict[str, Any] = Field(default_factory=dict)

    def promote(self, stage: ModelStage) -> None:
        self.stage = stage

    def approve(self, approver: str) -> None:
        if approver not in self.approved_by:
            self.approved_by.append(approver)
