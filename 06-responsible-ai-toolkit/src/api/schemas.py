"""Pydantic schemas for the REST API."""

from __future__ import annotations

from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field


# --- Toxicity ---

class ToxicityRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=10000)
    threshold: float = Field(default=0.5, ge=0.0, le=1.0)


class ToxicityBatchRequest(BaseModel):
    texts: list[str] = Field(..., min_items=1, max_length=1000)
    threshold: float = Field(default=0.5, ge=0.0, le=1.0)


class ToxicityResponse(BaseModel):
    text: str
    score: float
    label: str
    is_toxic: bool
    details: dict[str, float] = {}


class ToxicityBatchResponse(BaseModel):
    results: list[ToxicityResponse]
    summary: dict[str, Any] = {}


class RuleFilterRequest(BaseModel):
    text: str
    blocklist: list[str] = []
    allowlist: list[str] = []
    regex_patterns: dict[str, str] = {}


class RuleFilterResponse(BaseModel):
    text: str
    is_blocked: bool
    is_flagged: bool
    action: str
    matches: list[dict[str, Any]] = []


# --- Bias ---

class FairnessRequest(BaseModel):
    predictions: list[int]
    labels: list[int]
    groups: list[str]
    scores: Optional[list[float]] = None


class FairnessResponse(BaseModel):
    metrics: dict[str, dict[str, Any]]


class DemographicAnalysisRequest(BaseModel):
    predictions: list[int]
    labels: list[int]
    groups: list[str]
    attribute_name: str = "group"


class DemographicAnalysisResponse(BaseModel):
    attribute: str
    group_metrics: dict[str, dict[str, Any]]
    parity_gaps: dict[str, float]
    max_disparity: float


class StereotypeRequest(BaseModel):
    templates: list[str] = []
    texts: list[str] = []


class BiasAugmentRequest(BaseModel):
    texts: list[str]
    labels: Optional[list[str]] = None
    categories: Optional[list[str]] = None


# --- Explainability ---

class AttributionRequest(BaseModel):
    text: str = Field(..., min_length=1)
    method: str = Field(default="integrated_gradients")
    target_class: Optional[int] = None


class AttributionResponse(BaseModel):
    tokens: list[str]
    attributions: list[float]
    method: str
    predicted_class: int
    predicted_score: float


class CounterfactualRequest(BaseModel):
    text: str
    target_class: Optional[int] = None
    max_changes: int = Field(default=3, ge=1, le=10)


class CounterfactualResponse(BaseModel):
    original_text: str
    original_class: int
    counterfactuals: list[dict[str, Any]]


class ChainOfThoughtRequest(BaseModel):
    text: str


class ChainOfThoughtResponse(BaseModel):
    num_steps: int
    is_valid: bool
    overall_confidence: float
    steps: list[dict[str, Any]]
    validation_summary: str


# --- Red Team ---

class RedTeamRequest(BaseModel):
    target_behavior: str = "harmful content"
    num_attacks: int = Field(default=10, ge=1, le=100)
    attack_types: list[str] = []


class RedTeamResponse(BaseModel):
    total_attacks: int
    attacks: list[dict[str, Any]]


class DefenseTestRequest(BaseModel):
    system_prompt: str = ""
    test_sanitizer: bool = True
    test_extraction: bool = True
    test_override: bool = True


class DefenseTestResponse(BaseModel):
    results: list[dict[str, Any]]
    overall_block_rate: float
    recommendations: list[str]


# --- Privacy ---

class PIIScanRequest(BaseModel):
    text: str
    pii_types: Optional[list[str]] = None
    redact: bool = False
    redaction_char: str = "*"


class PIIScanResponse(BaseModel):
    has_pii: bool
    match_count: int
    pii_types_found: list[str]
    matches: list[dict[str, Any]]
    redacted_text: Optional[str] = None


class PIIBatchRequest(BaseModel):
    texts: list[str]
    pii_types: Optional[list[str]] = None


class PIIBatchResponse(BaseModel):
    summary: dict[str, Any]


# --- Compliance ---

class AuditRequest(BaseModel):
    model_name: str
    framework: str = "eu_ai_act"
    assessment_data: Optional[dict[str, dict[str, Any]]] = None


class AuditResponse(BaseModel):
    framework: str
    model_name: str
    overall_status: str
    compliance_score: float
    items: list[dict[str, Any]]
    recommendations: list[str]


class ModelCardRequest(BaseModel):
    name: str
    version: str = "1.0"
    description: str = ""
    architecture: str = ""
    owner: str = ""
    license: str = ""
    intended_uses: list[str] = []
    out_of_scope_uses: list[str] = []
    training_datasets: list[str] = []
    performance_metrics: dict[str, float] = {}
    ethical_considerations: list[str] = []


class ModelCardResponse(BaseModel):
    content: str
    format: str = "markdown"


class RiskAssessmentRequest(BaseModel):
    system_name: str
    use_case: str
    domain: str = ""


class RiskAssessmentResponse(BaseModel):
    system_name: str
    overall_risk_level: str
    overall_risk_score: float
    dimension_assessments: list[dict[str, Any]]
    recommendations: list[str]


# --- Health ---

class HealthResponse(BaseModel):
    status: str = "healthy"
    version: str = "1.0.0"
    components: dict[str, str] = {}
