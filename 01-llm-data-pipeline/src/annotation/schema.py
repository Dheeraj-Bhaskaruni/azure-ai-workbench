"""Pydantic models for annotation tasks and workflows."""

from datetime import datetime
from enum import Enum
from uuid import uuid4

from pydantic import BaseModel, Field


class LabelType(str, Enum):
    CLASSIFICATION = "classification"
    NER = "ner"
    SPAN = "span"
    TEXT = "text"
    RATING = "rating"


class TaskStatus(str, Enum):
    PENDING = "pending"
    ASSIGNED = "assigned"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    REVIEW = "review"
    REJECTED = "rejected"


class AnnotationLabel(BaseModel):
    name: str
    label_type: LabelType
    options: list[str] = Field(default_factory=list)
    required: bool = True
    description: str = ""


class Annotator(BaseModel):
    id: str = Field(default_factory=lambda: uuid4().hex[:12])
    name: str
    email: str = ""
    expertise: list[str] = Field(default_factory=list)
    max_tasks_per_day: int = 50


class AnnotationResult(BaseModel):
    task_id: str
    annotator_id: str
    labels: dict[str, str | list[str] | int | float]
    confidence: float = 1.0
    time_spent_seconds: int = 0
    notes: str = ""
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class AnnotationTask(BaseModel):
    id: str = Field(default_factory=lambda: uuid4().hex[:12])
    text: str
    instruction: str = ""
    label_schema: list[AnnotationLabel] = Field(default_factory=list)
    status: TaskStatus = TaskStatus.PENDING
    assignee: str | None = None
    results: list[AnnotationResult] = Field(default_factory=list)
    metadata: dict = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)
    priority: int = 0
