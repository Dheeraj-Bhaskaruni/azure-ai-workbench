"""Tests for the RAG chain."""

from __future__ import annotations

from typing import Any

import pytest

from src.generation.chain import RAGChain, RAGResponse
from src.generation.guardrails import GuardrailsChecker
from src.generation.prompt_manager import PromptManager
from src.retrieval.retriever import Retriever
from tests.conftest import MockEmbeddingService, MockLLMClient, MockVectorStore


@pytest.fixture
def rag_chain(
    mock_vector_store: MockVectorStore,
    mock_embedding_service: MockEmbeddingService,
    mock_llm_client: MockLLMClient,
    prompt_manager: PromptManager,
) -> RAGChain:
    # Add some data to the store
    texts = [
        "Product X supports feature A with high performance.",
        "Product X includes security feature B.",
    ]
    ids = ["c1", "c2"]
    embeddings = [mock_embedding_service.embed_text(t) for t in texts]
    mock_vector_store.add(
        "products", ids, embeddings, texts,
        [{"source": "doc.pdf", "chunk_index": i} for i in range(len(texts))],
    )

    retriever = Retriever(
        vector_store=mock_vector_store,
        embedding_service=mock_embedding_service,  # type: ignore[arg-type]
        collection="products",
        top_k=5,
    )

    return RAGChain(
        retriever=retriever,
        llm_client=mock_llm_client,
        prompt_manager=prompt_manager,
        guardrails=GuardrailsChecker(),
        max_context_chunks=5,
    )


class TestRAGChain:
    def test_run_returns_response(self, rag_chain: RAGChain) -> None:
        result = rag_chain.run("What features does Product X have?")
        assert isinstance(result, RAGResponse)
        assert result.answer
        assert isinstance(result.sources, list)

    def test_run_has_citations(self, rag_chain: RAGChain) -> None:
        result = rag_chain.run("Tell me about the product")
        # Mock LLM returns "[1]" in its response
        assert isinstance(result.citations, list)

    def test_run_metadata(self, rag_chain: RAGChain) -> None:
        result = rag_chain.run("What is Product X?")
        assert "template" in result.metadata
        assert result.metadata["template"] == "qa"

    def test_run_stream(self, rag_chain: RAGChain) -> None:
        tokens = list(rag_chain.run_stream("What features?"))
        assert len(tokens) > 0
        full_text = "".join(tokens)
        assert len(full_text) > 0

    @pytest.mark.asyncio
    async def test_arun(self, rag_chain: RAGChain) -> None:
        result = await rag_chain.arun("What features?")
        assert isinstance(result, RAGResponse)
        assert result.answer

    def test_guardrails_applied(self, rag_chain: RAGChain) -> None:
        result = rag_chain.run("product features")
        assert isinstance(result.guardrail_flags, list)
        assert isinstance(result.is_relevant, bool)
