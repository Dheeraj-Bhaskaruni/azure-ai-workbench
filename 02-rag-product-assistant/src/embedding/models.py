"""Pydantic models for the embedding subsystem."""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


class EmbeddingConfig(BaseModel):
    """Configuration for an embedding model."""

    model_name: str = "all-MiniLM-L6-v2"
    dimension: int = 384
    batch_size: int = 64
    device: str = "cpu"
    normalize: bool = True
    cache_enabled: bool = True
    cache_ttl: int = 86400


class EmbeddingResult(BaseModel):
    """Result of embedding one or more texts."""

    embeddings: list[list[float]]
    model_name: str
    dimension: int
    token_counts: Optional[list[int]] = None
    cached_count: int = Field(default=0, description="Number of embeddings served from cache")
    computed_count: int = Field(default=0, description="Number of embeddings freshly computed")
