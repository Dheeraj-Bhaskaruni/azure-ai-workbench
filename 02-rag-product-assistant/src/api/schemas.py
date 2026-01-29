"""Request and response Pydantic models for the API."""

from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, Field


# ── Query ────────────────────────────────────────────────────────────────────

class QueryRequest(BaseModel):
    """Request body for the /query endpoint."""

    query: str = Field(..., min_length=1, max_length=2000, description="User question")
    collection: str = Field(default="products", description="Collection to search")
    top_k: int = Field(default=5, ge=1, le=50, description="Number of results")
    use_mmr: bool = Field(default=False, description="Use MMR reranking for diversity")
    use_reranker: bool = Field(default=False, description="Use cross-encoder reranking")
    use_hybrid: bool = Field(default=False, description="Use hybrid BM25+vector retrieval")
    stream: bool = Field(default=False, description="Stream the response via SSE")
    filter_metadata: Optional[dict[str, Any]] = Field(default=None, description="Metadata filters")
    template_name: Optional[str] = Field(default=None, description="Prompt template name override")
    session_id: Optional[str] = Field(default=None, description="Session ID for A/B test routing")


class SourceResponse(BaseModel):
    """A single source reference in the response."""

    id: str
    content: str
    score: float
    metadata: dict[str, Any] = Field(default_factory=dict)


class CitationResponse(BaseModel):
    """A single citation in the response."""

    citation_id: int
    source_id: str
    text_span: str


class QueryResponse(BaseModel):
    """Response body for the /query endpoint."""

    answer: str
    sources: list[SourceResponse] = Field(default_factory=list)
    citations: list[CitationResponse] = Field(default_factory=list)
    is_relevant: bool = True
    guardrail_flags: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


# ── Documents ────────────────────────────────────────────────────────────────

class DocumentUploadRequest(BaseModel):
    """Metadata for document upload (file sent as multipart)."""

    collection: str = Field(default="products")
    tags: list[str] = Field(default_factory=list)
    chunking_strategy: str = Field(default="recursive")
    chunk_size: int = Field(default=512, ge=64, le=4096)
    chunk_overlap: int = Field(default=64, ge=0, le=512)


class DocumentResponse(BaseModel):
    """Response for a single document."""

    id: str
    source: str
    title: Optional[str] = None
    document_type: Optional[str] = None
    chunk_count: int = 0
    metadata: dict[str, Any] = Field(default_factory=dict)


class DocumentListResponse(BaseModel):
    """Response for listing documents."""

    documents: list[DocumentResponse] = Field(default_factory=list)
    total: int = 0


class DocumentDeleteResponse(BaseModel):
    """Response for document deletion."""

    deleted_ids: list[str] = Field(default_factory=list)
    deleted_chunks: int = 0


# ── Collections ──────────────────────────────────────────────────────────────

class CollectionCreateRequest(BaseModel):
    """Request to create a new collection."""

    name: str = Field(..., min_length=1, max_length=100)
    dimension: int = Field(default=384, ge=1)
    distance_fn: str = Field(default="cosine")


class CollectionResponse(BaseModel):
    """Response for a single collection."""

    name: str
    document_count: int = 0


class CollectionListResponse(BaseModel):
    """Response for listing collections."""

    collections: list[CollectionResponse] = Field(default_factory=list)


# ── Evaluation ───────────────────────────────────────────────────────────────

class EvalTriggerRequest(BaseModel):
    """Request to trigger an evaluation run."""

    dataset_path: str = Field(..., description="Path to JSONL evaluation dataset")
    collection: str = Field(default="products")
    top_k: int = Field(default=5, ge=1, le=50)
    metrics: list[str] = Field(
        default_factory=lambda: ["recall", "mrr", "ndcg", "faithfulness"],
    )


class EvalResultResponse(BaseModel):
    """Response containing evaluation results."""

    recall_at_k: dict[str, float] = Field(default_factory=dict)
    mrr: float = 0.0
    ndcg_at_k: dict[str, float] = Field(default_factory=dict)
    faithfulness: float = 0.0
    num_samples: int = 0


# ── Health ───────────────────────────────────────────────────────────────────

class HealthResponse(BaseModel):
    """Health check response."""

    status: str = "ok"
    version: str = ""
    services: dict[str, str] = Field(default_factory=dict)
