"""Tests for SemanticMemory in fallback (in-memory) mode."""

from __future__ import annotations

import pytest

from src.memory.base import MemoryEntry
from src.memory.semantic import SemanticMemory, _cosine_similarity


def test_cosine_similarity_identical():
    v = [1.0, 0.0, 0.0]
    assert _cosine_similarity(v, v) == pytest.approx(1.0)


def test_cosine_similarity_orthogonal():
    a = [1.0, 0.0]
    b = [0.0, 1.0]
    assert _cosine_similarity(a, b) == pytest.approx(0.0)


def test_cosine_similarity_zero_vector():
    a = [0.0, 0.0]
    b = [1.0, 0.0]
    assert _cosine_similarity(a, b) == 0.0


@pytest.fixture
def memory():
    return SemanticMemory(cosmos_client=None)


async def test_store_with_embedding(memory: SemanticMemory):
    entry = MemoryEntry(
        content="Machine learning basics",
        embedding=[0.1, 0.2, 0.3],
    )
    entry_id = await memory.store(entry)
    assert entry_id == entry.id


async def test_retrieve(memory: SemanticMemory):
    entry = MemoryEntry(content="AI concepts", embedding=[0.5, 0.5])
    entry_id = await memory.store(entry)
    retrieved = await memory.retrieve(entry_id)
    assert retrieved is not None
    assert retrieved.content == "AI concepts"


async def test_delete(memory: SemanticMemory):
    entry = MemoryEntry(content="Temporary", embedding=[1.0, 0.0])
    entry_id = await memory.store(entry)
    deleted = await memory.delete(entry_id)
    assert deleted is True
    assert await memory.retrieve(entry_id) is None


async def test_search_with_embedding(memory: SemanticMemory):
    """Verify cosine similarity ranking in fallback mode."""
    # Entry A is aligned with query [1,0,0]
    entry_a = MemoryEntry(content="Entry A", embedding=[1.0, 0.0, 0.0])
    # Entry B is orthogonal to query
    entry_b = MemoryEntry(content="Entry B", embedding=[0.0, 1.0, 0.0])
    await memory.store(entry_a)
    await memory.store(entry_b)

    # Patch _embed to return a fixed query vector
    from unittest.mock import AsyncMock

    memory._embed = AsyncMock(return_value=[1.0, 0.0, 0.0])
    results = await memory.search("anything", top_k=2)
    assert len(results) == 2
    # Entry A should rank first (highest cosine similarity)
    assert results[0].content == "Entry A"


async def test_search_no_embeddings(memory: SemanticMemory):
    """When embeddings are None, search gracefully handles them."""
    await memory.store(MemoryEntry(content="No embedding entry"))
    from unittest.mock import AsyncMock

    memory._embed = AsyncMock(return_value=[1.0, 0.0])
    results = await memory.search("anything")
    assert isinstance(results, list)


async def test_clear(memory: SemanticMemory):
    await memory.store(MemoryEntry(content="a", embedding=[1.0]))
    await memory.clear()
    assert await memory.retrieve("any") is None
