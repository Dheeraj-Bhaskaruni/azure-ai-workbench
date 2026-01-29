"""Dependency injection for FastAPI services."""

from __future__ import annotations

from functools import lru_cache
from typing import Optional

from src.config.settings import Settings, get_settings
from src.embedding.cache import EmbeddingCache
from src.embedding.embedder import EmbeddingService
from src.embedding.models import EmbeddingConfig
from src.generation.chain import RAGChain
from src.generation.guardrails import GuardrailsChecker
from src.generation.llm_client import BaseLLMClient, OpenAIClient
from src.generation.prompt_manager import PromptManager
from src.retrieval.reranker import CrossEncoderReranker
from src.retrieval.retriever import Retriever
from src.vectorstore.base import VectorStore
from src.vectorstore.factory import create_vector_store


@lru_cache()
def get_cached_settings() -> Settings:
    """Return cached application settings."""
    return get_settings()


class ServiceContainer:
    """Holds all shared service instances for dependency injection."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self._settings = settings or get_cached_settings()
        self._vector_store: Optional[VectorStore] = None
        self._embedding_service: Optional[EmbeddingService] = None
        self._embedding_cache: Optional[EmbeddingCache] = None
        self._llm_client: Optional[BaseLLMClient] = None
        self._prompt_manager: Optional[PromptManager] = None
        self._retriever: Optional[Retriever] = None
        self._reranker: Optional[CrossEncoderReranker] = None
        self._guardrails: Optional[GuardrailsChecker] = None
        self._rag_chain: Optional[RAGChain] = None

    @property
    def settings(self) -> Settings:
        return self._settings

    @property
    def vector_store(self) -> VectorStore:
        if self._vector_store is None:
            self._vector_store = create_vector_store(self._settings)
        return self._vector_store

    @property
    def embedding_cache(self) -> EmbeddingCache:
        if self._embedding_cache is None:
            self._embedding_cache = EmbeddingCache(
                redis_url=self._settings.redis_url,
                ttl=self._settings.redis_embedding_cache_ttl,
            )
        return self._embedding_cache

    @property
    def embedding_service(self) -> EmbeddingService:
        if self._embedding_service is None:
            config = EmbeddingConfig(
                model_name=self._settings.embedding_model_name,
                dimension=self._settings.embedding_dimension,
                batch_size=self._settings.embedding_batch_size,
                device=self._settings.embedding_device,
            )
            try:
                cache = self.embedding_cache
            except Exception:
                cache = None
            self._embedding_service = EmbeddingService(config=config, cache=cache)
        return self._embedding_service

    @property
    def llm_client(self) -> BaseLLMClient:
        if self._llm_client is None:
            api_key = self._settings.openai_api_key.get_secret_value() if self._settings.openai_api_key else ""
            self._llm_client = OpenAIClient(
                api_key=api_key,
                model=self._settings.openai_model,
                temperature=self._settings.openai_temperature,
                max_tokens=self._settings.openai_max_tokens,
                base_url=self._settings.openai_base_url,
                azure_endpoint=self._settings.azure_openai_endpoint,
                azure_api_version=self._settings.azure_openai_api_version,
            )
        return self._llm_client

    @property
    def prompt_manager(self) -> PromptManager:
        if self._prompt_manager is None:
            self._prompt_manager = PromptManager(self._settings.prompts_dir)
        return self._prompt_manager

    @property
    def retriever(self) -> Retriever:
        if self._retriever is None:
            self._retriever = Retriever(
                vector_store=self.vector_store,
                embedding_service=self.embedding_service,
                collection=self._settings.chromadb_collection,
                top_k=self._settings.retrieval_top_k,
                mmr_lambda=self._settings.retrieval_mmr_lambda,
            )
        return self._retriever

    @property
    def reranker(self) -> CrossEncoderReranker:
        if self._reranker is None:
            self._reranker = CrossEncoderReranker(
                model_name=self._settings.reranker_model,
                top_k=self._settings.retrieval_rerank_top_k,
            )
        return self._reranker

    @property
    def guardrails(self) -> GuardrailsChecker:
        if self._guardrails is None:
            self._guardrails = GuardrailsChecker()
        return self._guardrails

    @property
    def rag_chain(self) -> RAGChain:
        if self._rag_chain is None:
            self._rag_chain = RAGChain(
                retriever=self.retriever,
                llm_client=self.llm_client,
                prompt_manager=self.prompt_manager,
                guardrails=self.guardrails,
                max_context_chunks=self._settings.retrieval_rerank_top_k,
            )
        return self._rag_chain


# Global container instance
_container: Optional[ServiceContainer] = None


def get_container() -> ServiceContainer:
    """Return the global service container (lazy init)."""
    global _container
    if _container is None:
        _container = ServiceContainer()
    return _container


def reset_container() -> None:
    """Reset the global service container (useful for testing)."""
    global _container
    _container = None
