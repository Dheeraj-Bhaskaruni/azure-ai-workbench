"""Application settings using Pydantic BaseSettings."""

from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class VectorStoreBackend(str, Enum):
    CHROMADB = "chromadb"
    WEAVIATE = "weaviate"


class EmbeddingProvider(str, Enum):
    SENTENCE_TRANSFORMERS = "sentence-transformers"
    OPENAI = "openai"


class LLMProvider(str, Enum):
    OPENAI = "openai"


class Settings(BaseSettings):
    """Central application configuration loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_nested_delimiter="__",
        case_sensitive=False,
        extra="ignore",
    )

    # ── General ──────────────────────────────────────────────────────────
    app_name: str = "RAG Product Assistant"
    app_version: str = "1.0.0"
    debug: bool = False
    log_level: str = "INFO"

    # ── Vector store ─────────────────────────────────────────────────────
    vector_store_backend: VectorStoreBackend = VectorStoreBackend.CHROMADB
    chromadb_host: str = "localhost"
    chromadb_port: int = 8000
    chromadb_collection: str = "products"
    weaviate_url: str = "http://localhost:8080"
    weaviate_api_key: Optional[SecretStr] = None
    weaviate_class_name: str = "ProductChunk"

    # ── Embedding ────────────────────────────────────────────────────────
    embedding_provider: EmbeddingProvider = EmbeddingProvider.SENTENCE_TRANSFORMERS
    embedding_model_name: str = "all-MiniLM-L6-v2"
    embedding_dimension: int = 384
    embedding_batch_size: int = 64
    embedding_device: str = "cpu"
    openai_embedding_model: str = "text-embedding-3-small"

    # ── LLM ──────────────────────────────────────────────────────────────
    llm_provider: LLMProvider = LLMProvider.OPENAI
    openai_api_key: Optional[SecretStr] = None
    openai_model: str = "gpt-4o"
    openai_temperature: float = 0.1
    openai_max_tokens: int = 2048
    openai_base_url: Optional[str] = None
    azure_openai_endpoint: Optional[str] = None
    azure_openai_api_version: str = "2024-12-01-preview"

    # ── Redis ────────────────────────────────────────────────────────────
    redis_url: str = "redis://localhost:6379/0"
    redis_embedding_cache_ttl: int = 86400  # 24 hours

    # ── Postgres ─────────────────────────────────────────────────────────
    postgres_dsn: str = "postgresql://rag_user:rag_pass@localhost:5432/rag_db"

    # ── Retrieval ────────────────────────────────────────────────────────
    retrieval_top_k: int = 10
    retrieval_rerank_top_k: int = 5
    retrieval_mmr_lambda: float = 0.7
    retrieval_hybrid_alpha: float = 0.5
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # ── Chunking ─────────────────────────────────────────────────────────
    chunk_size: int = 512
    chunk_overlap: int = 64
    chunking_strategy: str = "recursive"

    # ── API ──────────────────────────────────────────────────────────────
    api_host: str = "0.0.0.0"
    api_port: int = 8080
    api_key: Optional[SecretStr] = None
    rate_limit_requests: int = 60
    rate_limit_window: int = 60
    cors_origins: list[str] = Field(default_factory=lambda: ["*"])

    # ── Prompts ──────────────────────────────────────────────────────────
    prompts_dir: str = "src/prompts/templates"


def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
