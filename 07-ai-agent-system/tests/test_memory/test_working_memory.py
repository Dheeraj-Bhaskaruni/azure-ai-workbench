"""Tests for WorkingMemory."""

from __future__ import annotations

import pytest

from src.memory.base import MemoryEntry
from src.memory.working import WorkingMemory


@pytest.fixture
def memory():
    return WorkingMemory(max_tokens=100)  # Small for eviction testing


async def test_store_and_retrieve(memory: WorkingMemory):
    entry = MemoryEntry(content="Hello world", metadata={"role": "user"})
    entry_id = await memory.store(entry)
    retrieved = await memory.retrieve(entry_id)
    assert retrieved is not None
    assert retrieved.content == "Hello world"


async def test_search_by_keyword(memory: WorkingMemory):
    await memory.store(MemoryEntry(content="Python is great for ML"))
    await memory.store(MemoryEntry(content="JavaScript runs in browsers"))
    results = await memory.search("Python")
    assert len(results) == 1
    assert "Python" in results[0].content


async def test_search_case_insensitive(memory: WorkingMemory):
    await memory.store(MemoryEntry(content="FastAPI is a modern framework"))
    results = await memory.search("fastapi")
    assert len(results) == 1


async def test_search_no_match(memory: WorkingMemory):
    await memory.store(MemoryEntry(content="Python ML"))
    results = await memory.search("xyznonexistent")
    assert results == []


async def test_search_with_filter(memory: WorkingMemory):
    await memory.store(MemoryEntry(content="Task result", metadata={"type": "task"}))
    await memory.store(MemoryEntry(content="Task note", metadata={"type": "note"}))
    results = await memory.search("Task", filters={"type": "task"})
    assert len(results) == 1
    assert results[0].metadata["type"] == "task"


async def test_delete(memory: WorkingMemory):
    entry = MemoryEntry(content="To be deleted")
    entry_id = await memory.store(entry)
    deleted = await memory.delete(entry_id)
    assert deleted is True
    retrieved = await memory.retrieve(entry_id)
    assert retrieved is None


async def test_delete_nonexistent(memory: WorkingMemory):
    deleted = await memory.delete("nonexistent-id")
    assert deleted is False


async def test_clear(memory: WorkingMemory):
    await memory.store(MemoryEntry(content="Entry 1"))
    await memory.store(MemoryEntry(content="Entry 2"))
    await memory.clear()
    assert len(memory) == 0


async def test_eviction_on_overflow():
    """Oldest entries should be evicted when capacity is exceeded."""
    # max_tokens=3 => max_chars=12; "first" (5 chars) fits, "second" (6 chars) fits (total 11),
    # but adding a 3rd entry "third" (5 chars) brings total to 16 > 12 and evicts "first".
    memory = WorkingMemory(max_tokens=3)
    e1 = MemoryEntry(content="first")   # 5 chars
    e2 = MemoryEntry(content="second")  # 6 chars
    e3 = MemoryEntry(content="third")   # 5 chars — total 16 > 12, evicts e1
    await memory.store(e1)
    await memory.store(e2)
    await memory.store(e3)
    # e1 should have been evicted
    assert await memory.retrieve(e1.id) is None
    assert await memory.retrieve(e2.id) is not None
    assert await memory.retrieve(e3.id) is not None


def test_to_messages(memory: WorkingMemory):
    import asyncio

    async def _fill():
        await memory.store(MemoryEntry(content="Hello", metadata={"role": "user"}))
        await memory.store(MemoryEntry(content="Hi there", metadata={"role": "assistant"}))

    asyncio.get_event_loop().run_until_complete(_fill())
    msgs = memory.to_messages()
    assert msgs[0] == {"role": "user", "content": "Hello"}
    assert msgs[1] == {"role": "assistant", "content": "Hi there"}
