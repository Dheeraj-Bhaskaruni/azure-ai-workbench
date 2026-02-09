"""Tests for dynamic batching."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.serving.batcher import BatcherStats, BatchRequest, DynamicBatcher


class TestBatcherStats:
    """Tests for BatcherStats."""

    def test_avg_latency_zero_batches(self) -> None:
        stats = BatcherStats()
        assert stats.avg_latency_ms == 0.0

    def test_avg_latency(self) -> None:
        stats = BatcherStats(
            batches_processed=10,
            total_latency_ms=1000.0,
        )
        assert stats.avg_latency_ms == 100.0

    def test_error_rate_zero_requests(self) -> None:
        stats = BatcherStats()
        assert stats.error_rate == 0.0

    def test_error_rate(self) -> None:
        stats = BatcherStats(
            total_requests=100,
            total_errors=5,
        )
        assert stats.error_rate == pytest.approx(0.05)


class TestBatchRequest:
    """Tests for BatchRequest."""

    def test_default_values(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            req = BatchRequest(
                request_id="test-1",
                prompt="Hello",
            )
            assert req.request_id == "test-1"
            assert req.prompt == "Hello"
            assert req.max_new_tokens == 512
            assert req.temperature == 0.7
            assert req.stream is False
        finally:
            loop.close()


class TestDynamicBatcher:
    """Tests for DynamicBatcher."""

    @pytest.fixture
    def mock_engine(self) -> AsyncMock:
        engine = AsyncMock()
        engine.generate.return_value = "Generated text"
        mock_tok = MagicMock()
        mock_tok.encode.return_value = [1, 2, 3, 4, 5]
        engine.get_tokenizer.return_value = mock_tok
        return engine

    @pytest.mark.asyncio
    async def test_batcher_start_stop(self, mock_engine: AsyncMock) -> None:
        batcher = DynamicBatcher(
            engine=mock_engine,
            max_batch_size=4,
            batch_timeout_ms=10.0,
        )
        await batcher.start()
        assert batcher._running is True

        await batcher.stop()
        assert batcher._running is False

    @pytest.mark.asyncio
    async def test_submit_request(self, mock_engine: AsyncMock) -> None:
        batcher = DynamicBatcher(
            engine=mock_engine,
            max_batch_size=4,
            batch_timeout_ms=50.0,
        )
        await batcher.start()

        try:
            request = BatchRequest(
                request_id="test-1",
                prompt="Hello world",
            )
            result = await asyncio.wait_for(
                batcher.submit(request),
                timeout=5.0,
            )
            assert result == "Generated text"
            assert batcher.stats.total_requests == 1
        finally:
            await batcher.stop()

    @pytest.mark.asyncio
    async def test_multiple_requests(self, mock_engine: AsyncMock) -> None:
        batcher = DynamicBatcher(
            engine=mock_engine,
            max_batch_size=4,
            batch_timeout_ms=100.0,
        )
        await batcher.start()

        try:
            requests = [
                BatchRequest(request_id=f"test-{i}", prompt=f"Prompt {i}")
                for i in range(3)
            ]

            tasks = [
                asyncio.create_task(
                    asyncio.wait_for(batcher.submit(req), timeout=5.0)
                )
                for req in requests
            ]

            results = await asyncio.gather(*tasks)
            assert len(results) == 3
            assert all(r == "Generated text" for r in results)
            assert batcher.stats.total_requests == 3
        finally:
            await batcher.stop()

    def test_queue_size(self, mock_engine: AsyncMock) -> None:
        batcher = DynamicBatcher(
            engine=mock_engine,
            max_batch_size=4,
            max_queue_size=100,
        )
        assert batcher.queue_size == 0
