"""Memory search and management routes."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException

from src.api.schemas import MemorySearchRequest, MemorySearchResponse, MemorySearchResult

router = APIRouter(prefix="/memory", tags=["Memory"])


def _get_memories() -> dict[str, Any]:
    from src.api.main import get_memories

    return get_memories()


@router.get("/search", response_model=MemorySearchResponse)
async def search_memory(
    query: str,
    memory_type: str = "episodic",
    top_k: int = 5,
    memories: dict[str, Any] = Depends(_get_memories),
) -> MemorySearchResponse:
    """Search episodic or semantic memory by keyword or semantic similarity."""
    if memory_type not in ("episodic", "semantic"):
        raise HTTPException(status_code=400, detail="memory_type must be 'episodic' or 'semantic'")

    store = memories.get(memory_type)
    if store is None:
        raise HTTPException(status_code=503, detail=f"{memory_type} memory not available")

    entries = await store.search(query=query, top_k=top_k)
    return MemorySearchResponse(
        query=query,
        memory_type=memory_type,
        results=[
            MemorySearchResult(
                id=e.id,
                content=e.content,
                source=e.source,
                metadata=e.metadata,
                created_at=e.created_at.isoformat() if e.created_at else None,
            )
            for e in entries
        ],
    )


@router.post("/search", response_model=MemorySearchResponse)
async def search_memory_post(
    request: MemorySearchRequest,
    memories: dict[str, Any] = Depends(_get_memories),
) -> MemorySearchResponse:
    """POST variant of memory search."""
    return await search_memory(
        query=request.query,
        memory_type=request.memory_type,
        top_k=request.top_k,
        memories=memories,
    )
