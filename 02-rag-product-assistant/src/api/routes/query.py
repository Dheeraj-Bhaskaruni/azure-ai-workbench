"""Query endpoint with SSE streaming support."""

from __future__ import annotations

import json
from typing import AsyncIterator

from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse

from src.api.dependencies import ServiceContainer, get_container
from src.api.schemas import (
    CitationResponse,
    QueryRequest,
    QueryResponse,
    SourceResponse,
)

router = APIRouter(prefix="/query", tags=["query"])


@router.post("", response_model=QueryResponse)
async def query(
    request: QueryRequest,
    container: ServiceContainer = Depends(get_container),
) -> QueryResponse | StreamingResponse:
    """Answer a question using RAG.

    Optionally streams the response as Server-Sent Events when `stream=True`.
    Falls back to direct LLM generation when vector store is unavailable.
    """
    try:
        chain = container.rag_chain
    except Exception:
        # Vector store unavailable — fall back to direct LLM answer
        llm = container.llm_client
        answer = llm.generate(
            request.query,
            system="You are a helpful AI assistant powered by Azure OpenAI. Answer the user's question concisely and accurately.",
        )
        return QueryResponse(
            answer=answer,
            sources=[],
            citations=[],
            is_relevant=True,
            guardrail_flags=[],
            metadata={"mode": "direct_llm", "note": "Vector store unavailable, answered via Azure OpenAI"},
        )

    if request.stream:
        return StreamingResponse(
            _stream_response(request, container),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    result = chain.run(
        query=request.query,
        filter_metadata=request.filter_metadata,
        use_mmr=request.use_mmr,
    )

    sources = [
        SourceResponse(
            id=s.id,
            content=s.content,
            score=s.score,
            metadata=s.metadata,
        )
        for s in result.sources
    ]

    citations = [
        CitationResponse(
            citation_id=c.citation_id,
            source_id=c.source_id,
            text_span=c.text_span,
        )
        for c in result.citations
    ]

    return QueryResponse(
        answer=result.answer,
        sources=sources,
        citations=citations,
        is_relevant=result.is_relevant,
        guardrail_flags=result.guardrail_flags,
        metadata=result.metadata,
    )


async def _stream_response(
    request: QueryRequest,
    container: ServiceContainer,
) -> AsyncIterator[str]:
    """Generate SSE events from streaming RAG output."""
    chain = container.rag_chain

    # Send sources first
    retriever = container.retriever
    results = retriever.retrieve(
        query=request.query,
        top_k=request.top_k,
        filter_metadata=request.filter_metadata,
        use_mmr=request.use_mmr,
    )

    sources_data = [
        {"id": s.id, "content": s.content[:200], "score": s.score, "metadata": s.metadata}
        for s in results
    ]
    yield f"event: sources\ndata: {json.dumps(sources_data)}\n\n"

    # Stream answer tokens
    for token in chain.run_stream(
        query=request.query,
        filter_metadata=request.filter_metadata,
        use_mmr=request.use_mmr,
    ):
        yield f"event: token\ndata: {json.dumps({'token': token})}\n\n"

    yield "event: done\ndata: {}\n\n"
