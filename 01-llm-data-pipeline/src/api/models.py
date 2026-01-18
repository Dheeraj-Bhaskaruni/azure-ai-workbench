"""Pydantic request/response models for API endpoints."""

from datetime import datetime

from pydantic import BaseModel, Field


class DatasetCreate(BaseModel):
    name: str
    description: str = ""
    source: str = ""
    tags: list[str] = Field(default_factory=list)


class DatasetResponse(BaseModel):
    name: str
    version: str
    description: str
    source: str
    row_count: int
    quality_scores: dict[str, float]
    tags: list[str]
    created_at: datetime


class DatasetListResponse(BaseModel):
    datasets: list[DatasetResponse]
    total: int


class QualityReportResponse(BaseModel):
    dataset_name: str
    quality_scores: dict[str, float]
    statistics: dict
    generated_at: datetime = Field(default_factory=datetime.utcnow)


class EvaluationRunRequest(BaseModel):
    model_name: str
    benchmark_names: list[str] = Field(default_factory=list)
    dataset_name: str | None = None
    config: dict = Field(default_factory=dict)


class EvaluationRunResponse(BaseModel):
    run_id: str
    status: str
    model_name: str
    metrics: dict[str, float] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=datetime.utcnow)


class EvaluationListResponse(BaseModel):
    evaluations: list[EvaluationRunResponse]
    total: int


class LeaderboardEntry(BaseModel):
    model_name: str
    rank: int
    metrics: dict[str, float]


class LeaderboardResponse(BaseModel):
    entries: list[LeaderboardEntry]
    metric_names: list[str]


class PipelineRunRequest(BaseModel):
    pipeline_type: str = "full"
    config: dict = Field(default_factory=dict)


class PipelineStatusResponse(BaseModel):
    run_id: str
    status: str
    pipeline_type: str
    steps_completed: list[str] = Field(default_factory=list)
    current_step: str | None = None
    started_at: datetime = Field(default_factory=datetime.utcnow)


class PipelineHistoryResponse(BaseModel):
    runs: list[PipelineStatusResponse]
    total: int
