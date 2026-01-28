"""RAG chain: retrieve -> context assembly -> prompt -> LLM -> parse -> citations."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Iterator, Optional

from src.config.logging_config import get_logger
from src.generation.citation import CitationExtractor, CitationResult
from src.generation.guardrails import GuardrailsChecker
from src.generation.llm_client import BaseLLMClient
from src.generation.prompt_manager import PromptManager
from src.retrieval.retriever import Retriever
from src.vectorstore.base import SearchResult

logger = get_logger(__name__)


@dataclass
class RAGResponse:
    """Complete response from the RAG chain."""

    answer: str
    sources: list[SearchResult]
    citations: list[CitationResult]
    metadata: dict[str, Any] = field(default_factory=dict)
    is_relevant: bool = True
    guardrail_flags: list[str] = field(default_factory=list)


class RAGChain:
    """Orchestrates the full RAG pipeline from query to cited answer."""

    def __init__(
        self,
        retriever: Retriever,
        llm_client: BaseLLMClient,
        prompt_manager: PromptManager,
        guardrails: Optional[GuardrailsChecker] = None,
        template_name: str = "qa",
        template_version: Optional[str] = None,
        max_context_chunks: int = 5,
    ) -> None:
        """Initialize the RAG chain.

        Args:
            retriever: Document retriever.
            llm_client: LLM client for generation.
            prompt_manager: Manager for prompt templates.
            guardrails: Optional guardrails checker.
            template_name: Name of the prompt template to use.
            template_version: Optional template version.
            max_context_chunks: Max number of chunks to include in context.
        """
        self._retriever = retriever
        self._llm = llm_client
        self._prompt_manager = prompt_manager
        self._guardrails = guardrails
        self._template_name = template_name
        self._template_version = template_version
        self._max_context_chunks = max_context_chunks
        self._citation_extractor = CitationExtractor()

    def _assemble_context(self, results: list[SearchResult]) -> str:
        """Build a numbered context string from search results.

        Args:
            results: Retrieved search results.

        Returns:
            Formatted context string with source references.
        """
        parts: list[str] = []
        for i, result in enumerate(results, 1):
            source = result.metadata.get("source", "unknown")
            parts.append(f"[{i}] (Source: {source})\n{result.content}")
        return "\n\n".join(parts)

    def run(
        self,
        query: str,
        filter_metadata: Optional[dict[str, Any]] = None,
        use_mmr: bool = False,
    ) -> RAGResponse:
        """Execute the full RAG pipeline synchronously.

        Args:
            query: User query.
            filter_metadata: Optional metadata filter for retrieval.
            use_mmr: Whether to use MMR reranking in retrieval.

        Returns:
            RAGResponse with answer, sources, citations, and guardrail results.
        """
        # 1. Retrieve
        results = self._retriever.retrieve(
            query=query,
            top_k=self._max_context_chunks,
            filter_metadata=filter_metadata,
            use_mmr=use_mmr,
        )

        # 2. Assemble context
        context = self._assemble_context(results)

        # 3. Render prompt
        template = self._prompt_manager.get(self._template_name, self._template_version)
        rendered = template.render(query=query, context=context)

        # 4. Generate
        answer = self._llm.generate(rendered["user"], system=rendered["system"])

        # 5. Extract citations
        citations = self._citation_extractor.extract(answer, results)

        # 6. Guardrails
        guardrail_flags: list[str] = []
        is_relevant = True
        if self._guardrails:
            if not self._guardrails.check_relevance(query, answer):
                guardrail_flags.append("low_relevance")
                is_relevant = False
            if self._guardrails.detect_hallucination(answer, context):
                guardrail_flags.append("possible_hallucination")
            safety_issues = self._guardrails.check_safety(answer)
            guardrail_flags.extend(safety_issues)

        logger.info(
            "rag_chain_complete",
            query_len=len(query),
            sources=len(results),
            citations=len(citations),
            flags=guardrail_flags,
        )

        return RAGResponse(
            answer=answer,
            sources=results,
            citations=citations,
            metadata={"template": self._template_name, "context_chunks": len(results)},
            is_relevant=is_relevant,
            guardrail_flags=guardrail_flags,
        )

    def run_stream(
        self,
        query: str,
        filter_metadata: Optional[dict[str, Any]] = None,
        use_mmr: bool = False,
    ) -> Iterator[str]:
        """Execute the RAG pipeline with streaming LLM output.

        Args:
            query: User query.
            filter_metadata: Optional metadata filter.
            use_mmr: Whether to use MMR reranking.

        Yields:
            Text chunks from the LLM.
        """
        results = self._retriever.retrieve(
            query=query,
            top_k=self._max_context_chunks,
            filter_metadata=filter_metadata,
            use_mmr=use_mmr,
        )
        context = self._assemble_context(results)
        template = self._prompt_manager.get(self._template_name, self._template_version)
        rendered = template.render(query=query, context=context)

        yield from self._llm.generate_stream(rendered["user"], system=rendered["system"])

    async def arun(
        self,
        query: str,
        filter_metadata: Optional[dict[str, Any]] = None,
        use_mmr: bool = False,
    ) -> RAGResponse:
        """Execute the full RAG pipeline asynchronously.

        Args:
            query: User query.
            filter_metadata: Optional metadata filter.
            use_mmr: Whether to use MMR reranking.

        Returns:
            RAGResponse with answer, sources, citations, and guardrail results.
        """
        results = self._retriever.retrieve(
            query=query,
            top_k=self._max_context_chunks,
            filter_metadata=filter_metadata,
            use_mmr=use_mmr,
        )
        context = self._assemble_context(results)
        template = self._prompt_manager.get(self._template_name, self._template_version)
        rendered = template.render(query=query, context=context)
        answer = await self._llm.agenerate(rendered["user"], system=rendered["system"])
        citations = self._citation_extractor.extract(answer, results)

        guardrail_flags: list[str] = []
        is_relevant = True
        if self._guardrails:
            if not self._guardrails.check_relevance(query, answer):
                guardrail_flags.append("low_relevance")
                is_relevant = False
            if self._guardrails.detect_hallucination(answer, context):
                guardrail_flags.append("possible_hallucination")
            safety_issues = self._guardrails.check_safety(answer)
            guardrail_flags.extend(safety_issues)

        return RAGResponse(
            answer=answer,
            sources=results,
            citations=citations,
            metadata={"template": self._template_name, "context_chunks": len(results)},
            is_relevant=is_relevant,
            guardrail_flags=guardrail_flags,
        )

    async def arun_stream(
        self,
        query: str,
        filter_metadata: Optional[dict[str, Any]] = None,
        use_mmr: bool = False,
    ) -> AsyncIterator[str]:
        """Execute the RAG pipeline with async streaming.

        Args:
            query: User query.
            filter_metadata: Optional metadata filter.
            use_mmr: Whether to use MMR reranking.

        Yields:
            Text chunks from the LLM.
        """
        results = self._retriever.retrieve(
            query=query,
            top_k=self._max_context_chunks,
            filter_metadata=filter_metadata,
            use_mmr=use_mmr,
        )
        context = self._assemble_context(results)
        template = self._prompt_manager.get(self._template_name, self._template_version)
        rendered = template.render(query=query, context=context)

        async for chunk in self._llm.agenerate_stream(rendered["user"], system=rendered["system"]):
            yield chunk
