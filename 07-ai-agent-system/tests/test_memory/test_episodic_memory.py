"""Tests for EpisodicMemory (in-memory fallback mode)."""

from __future__ import annotations

import pytest

from src.memory.base import MemoryEntry
from src.memory.episodic import EpisodicMemory


@pytest.fixture
def memory():
    return EpisodicMemory(cosmos_client=None)


async def test_store_and_retrieve(memory: EpisodicMemory):
    entry = MemoryEntry(content="Completed task: analyse sales data", source="data_agent")
    entry_id = await memory.store(entry)
    retrieved = await memory.retrieve(entry_id)
    assert retrieved is not None
    assert retrieved.content == entry.content


async def test_retrieve_nonexistent(memory: EpisodicMemory):
    result = await memory.retrieve("nonexistent-id")
    assert result is None


async def test_search_keyword(memory: EpisodicMemory):
    await memory.store(MemoryEntry(content="Python code generation task completed"))
    await memory.store(MemoryEntry(content="SQL query for sales data"))
    results = await memory.search("Python")
    assert len(results) == 1
    assert "Python" in results[0].content


async def test_search_returns_top_k(memory: EpisodicMemory):
    for i in range(10):
        await memory.store(MemoryEntry(content=f"task result {i}"))
    results = await memory.search("task", top_k=3)
    assert len(results) <= 3


async def test_delete(memory: EpisodicMemory):
    entry = MemoryEntry(content="deletable entry")
    entry_id = await memory.store(entry)
    deleted = await memory.delete(entry_id)
    assert deleted is True
    assert await memory.retrieve(entry_id) is None


async def test_clear(memory: EpisodicMemory):
    await memory.store(MemoryEntry(content="entry 1"))
    await memory.store(MemoryEntry(content="entry 2"))
    await memory.clear()
    results = await memory.search("entry")
    assert results == []


async def test_search_empty_store(memory: EpisodicMemory):
    results = await memory.search("anything")
    assert results == []
