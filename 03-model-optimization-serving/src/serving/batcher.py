"""Dynamic batching with asyncio.Queue for inference requests."""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Optional

from src.serving.engine import InferenceEngine

logger = logging.getLogger(__name__)


@dataclass
class BatchRequest:
    """A single inference request waiting to be batched."""

    request_id: str
    prompt: str
    max_new_tokens: int = 512
    temperature: float = 0.7
    top_p: float = 1.0
    top_k: int = 50
    stop: Optional[list[str]] = None
    stream: bool = False
    kwargs: dict[str, Any] = field(default_factory=dict)
    future: asyncio.Future = field(default_factory=lambda: asyncio.get_event_loop().create_future())
    created_at: float = field(default_factory=time.time)


@dataclass
class BatchResult:
    """Result for a single request within a batch."""

    request_id: str
    text: str
    finish_reason: str = "stop"
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0


class DynamicBatcher:
    """Collects incoming requests into batches for efficient GPU utilization.

    Batches are dispatched when either the batch is full or a timeout occurs,
    whichever comes first.
    """

    def __init__(
        self,
        engine: InferenceEngine,
        max_batch_size: int = 32,
        batch_timeout_ms: float = 50.0,
        max_queue_size: int = 1000,
    ) -> None:
        self.engine = engine
        self.max_batch_size = max_batch_size
        self.batch_timeout_s = batch_timeout_ms / 1000.0
        self.max_queue_size = max_queue_size
        self._queue: asyncio.Queue[BatchRequest] = asyncio.Queue(maxsize=max_queue_size)
        self._running = False
        self._task: Optional[asyncio.Task[None]] = None
        self._stats = BatcherStats()

    async def start(self) -> None:
        """Start the batching loop."""
        if self._running:
            return
        self._running = True
        self._task = asyncio.create_task(self._batch_loop())
        logger.info(
            "Dynamic batcher started: max_batch=%d, timeout=%.1fms",
            self.max_batch_size,
            self.batch_timeout_s * 1000,
        )

    async def stop(self) -> None:
        """Stop the batching loop gracefully."""
        self._running = False
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        logger.info("Dynamic batcher stopped")

    async def submit(self, request: BatchRequest) -> str:
        """Submit a request for batched inference.

        Args:
            request: The inference request.

        Returns:
            Generated text result.

        Raises:
            asyncio.QueueFull: If the queue is at capacity.
            asyncio.TimeoutError: If the request times out.
        """
        self._stats.total_requests += 1
        await self._queue.put(request)
        self._stats.queue_depth = self._queue.qsize()

        result = await request.future
        return result

    async def _batch_loop(self) -> None:
        """Main loop that collects and processes batches."""
        while self._running:
            batch = await self._collect_batch()
            if batch:
                await self._process_batch(batch)

    async def _collect_batch(self) -> list[BatchRequest]:
        """Collect requests up to max_batch_size or timeout."""
        batch: list[BatchRequest] = []

        try:
            first = await asyncio.wait_for(
                self._queue.get(), timeout=self.batch_timeout_s
            )
            batch.append(first)
        except asyncio.TimeoutError:
            return batch

        deadline = time.monotonic() + self.batch_timeout_s

        while len(batch) < self.max_batch_size:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            try:
                request = await asyncio.wait_for(
                    self._queue.get(), timeout=remaining
                )
                batch.append(request)
            except asyncio.TimeoutError:
                break

        self._stats.batches_processed += 1
        self._stats.avg_batch_size = (
            (self._stats.avg_batch_size * (self._stats.batches_processed - 1) + len(batch))
            / self._stats.batches_processed
        )

        return batch

    async def _process_batch(self, batch: list[BatchRequest]) -> None:
        """Process a collected batch of requests."""
        logger.debug("Processing batch of %d requests", len(batch))
        start_time = time.perf_counter()

        tokenizer_or_coro = self.engine.get_tokenizer()
        if asyncio.iscoroutine(tokenizer_or_coro):
            tokenizer = await tokenizer_or_coro
        else:
            tokenizer = tokenizer_or_coro

        tasks = []
        for request in batch:
            task = self._process_single(request, tokenizer)
            tasks.append(task)

        await asyncio.gather(*tasks, return_exceptions=True)

        elapsed_ms = (time.perf_counter() - start_time) * 1000
        self._stats.total_latency_ms += elapsed_ms

    async def _process_single(
        self, request: BatchRequest, tokenizer: Any
    ) -> None:
        """Process a single request within a batch."""
        try:
            start_time = time.perf_counter()

            text = await self.engine.generate(
                prompt=request.prompt,
                max_new_tokens=request.max_new_tokens,
                temperature=request.temperature,
                top_p=request.top_p,
                top_k=request.top_k,
                stop=request.stop,
                **request.kwargs,
            )

            elapsed_ms = (time.perf_counter() - start_time) * 1000

            prompt_tokens = len(tokenizer.encode(request.prompt))
            completion_tokens = len(tokenizer.encode(text))

            result = BatchResult(
                request_id=request.request_id,
                text=text,
                finish_reason="stop",
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                latency_ms=elapsed_ms,
            )

            if not request.future.done():
                request.future.set_result(text)

            self._stats.total_tokens += completion_tokens

        except Exception as e:
            logger.error("Error processing request %s: %s", request.request_id, e)
            self._stats.total_errors += 1
            if not request.future.done():
                request.future.set_exception(e)

    @property
    def stats(self) -> BatcherStats:
        """Return current batcher statistics."""
        self._stats.queue_depth = self._queue.qsize()
        return self._stats

    @property
    def queue_size(self) -> int:
        """Current number of pending requests."""
        return self._queue.qsize()


@dataclass
class BatcherStats:
    """Statistics for the dynamic batcher."""

    total_requests: int = 0
    batches_processed: int = 0
    avg_batch_size: float = 0.0
    total_tokens: int = 0
    total_errors: int = 0
    total_latency_ms: float = 0.0
    queue_depth: int = 0

    @property
    def avg_latency_ms(self) -> float:
        """Average batch processing latency."""
        if self.batches_processed == 0:
            return 0.0
        return self.total_latency_ms / self.batches_processed

    @property
    def error_rate(self) -> float:
        """Error rate as a fraction of total requests."""
        if self.total_requests == 0:
            return 0.0
        return self.total_errors / self.total_requests
