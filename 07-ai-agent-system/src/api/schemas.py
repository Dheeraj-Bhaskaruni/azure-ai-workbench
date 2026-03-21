"""Pydantic request/response schemas for the API layer."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Optional

from pydantic import BaseModel, Field


# ── Health ────────────────────────────────────────────────────────────────────

class HealthResponse(BaseModel):
    status: str
    version: str
    services: dict[str, str] = Field(default_factory=dict)


# ── Tasks ─────────────────────────────────────────────────────────────────────

class TaskSubmitRequest(BaseModel):
    goal: str = Field(..., description="The high-level goal for the agent system to accomplish.")
    context: Optional[dict[str, Any]] = Field(None, description="Optional additional context.")


class TaskStatusResponse(BaseModel):
    id: str
    goal: str
    status: str
    created_at: str
    result: Optional[dict[str, Any]] = None
    error: Optional[str] = None
    plan: Optional[dict[str, Any]] = None


# ── Chat ──────────────────────────────────────────────────────────────────────

class ChatMessage(BaseModel):
    role: str = Field(..., description="'user' or 'assistant'")
    content: str


class ChatRequest(BaseModel):
    message: str
    conversation_id: Optional[str] = None
    agent_name: Optional[str] = Field(
        None, description="Route directly to a named agent (optional)."
    )


class ChatResponse(BaseModel):
    conversation_id: str
    message: str
    agent_name: str
    steps: list[dict[str, Any]] = Field(default_factory=list)
    tool_calls: int = 0


# ── Agents ────────────────────────────────────────────────────────────────────

class AgentCapability(BaseModel):
    name: str
    description: str
    allowed_tools: list[str]


class AgentInvokeRequest(BaseModel):
    task: str
    context: Optional[dict[str, Any]] = None


class AgentInvokeResponse(BaseModel):
    agent_name: str
    task: str
    answer: str
    steps: list[dict[str, Any]]
    tool_calls: int
    success: bool
    error: Optional[str] = None
    duration_seconds: Optional[float] = None


# ── Memory ────────────────────────────────────────────────────────────────────

class MemorySearchRequest(BaseModel):
    query: str
    memory_type: str = Field("episodic", description="'episodic' or 'semantic'")
    top_k: int = Field(5, ge=1, le=50)


class MemorySearchResult(BaseModel):
    id: str
    content: str
    source: Optional[str] = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: Optional[str] = None


class MemorySearchResponse(BaseModel):
    query: str
    results: list[MemorySearchResult]
    memory_type: str


# ── Tools ─────────────────────────────────────────────────────────────────────

class ToolInfo(BaseModel):
    name: str
    description: str
    parameters_schema: dict[str, Any]


class ToolRegisterRequest(BaseModel):
    name: str
    description: str
    parameters_schema: dict[str, Any]
    # For custom tools, implementation is provided as a Python code string
    implementation: Optional[str] = None


class ToolInvokeRequest(BaseModel):
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
