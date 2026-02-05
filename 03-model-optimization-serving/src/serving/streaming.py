"""Server-Sent Events (SSE) streaming handler for token-by-token generation."""

from __future__ import annotations

import json
import logging
import time
import uuid
from typing import Any, AsyncIterator

from src.serving.engine import InferenceEngine
from src.serving.request_models import (
    ChatCompletionStreamChoice,
    ChatCompletionStreamDelta,
    ChatCompletionStreamResponse,
    Role,
)

logger = logging.getLogger(__name__)


class SSEStreamHandler:
    """Handles Server-Sent Events streaming for chat completions.

    Converts an async token stream into SSE-formatted chunks compatible
    with the OpenAI streaming API protocol.
    """

    def __init__(
        self,
        engine: InferenceEngine,
        model_name: str,
        chunk_size: int = 1,
    ) -> None:
        self.engine = engine
        self.model_name = model_name
        self.chunk_size = chunk_size

    async def stream_chat_completion(
        self,
        prompt: str,
        request_id: str | None = None,
        max_new_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 1.0,
        top_k: int = 50,
        stop: list[str] | None = None,
    ) -> AsyncIterator[str]:
        """Stream a chat completion as SSE events.

        Yields SSE-formatted strings like:
            data: {"id": "...", "object": "chat.completion.chunk", ...}

        Ends with:
            data: [DONE]

        Args:
            prompt: The formatted prompt string.
            request_id: Optional request ID.
            max_new_tokens: Max tokens to generate.
            temperature: Sampling temperature.
            top_p: Nucleus sampling probability.
            top_k: Top-k sampling parameter.
            stop: Stop sequences.

        Yields:
            SSE-formatted string chunks.
        """
        if request_id is None:
            request_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"

        created = int(time.time())

        # Send initial chunk with role
        initial_chunk = ChatCompletionStreamResponse(
            id=request_id,
            created=created,
            model=self.model_name,
            choices=[
                ChatCompletionStreamChoice(
                    index=0,
                    delta=ChatCompletionStreamDelta(role=Role.ASSISTANT),
                    finish_reason=None,
                )
            ],
        )
        yield _format_sse(initial_chunk.model_dump())

        token_buffer: list[str] = []
        total_tokens = 0

        async for token in self.engine.generate_stream(
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            stop=stop,
        ):
            token_buffer.append(token)
            total_tokens += 1

            if len(token_buffer) >= self.chunk_size:
                content = "".join(token_buffer)
                token_buffer.clear()

                chunk = ChatCompletionStreamResponse(
                    id=request_id,
                    created=created,
                    model=self.model_name,
                    choices=[
                        ChatCompletionStreamChoice(
                            index=0,
                            delta=ChatCompletionStreamDelta(content=content),
                            finish_reason=None,
                        )
                    ],
                )
                yield _format_sse(chunk.model_dump())

        # Flush remaining tokens
        if token_buffer:
            content = "".join(token_buffer)
            chunk = ChatCompletionStreamResponse(
                id=request_id,
                created=created,
                model=self.model_name,
                choices=[
                    ChatCompletionStreamChoice(
                        index=0,
                        delta=ChatCompletionStreamDelta(content=content),
                        finish_reason=None,
                    )
                ],
            )
            yield _format_sse(chunk.model_dump())

        # Send final chunk with finish_reason
        final_chunk = ChatCompletionStreamResponse(
            id=request_id,
            created=created,
            model=self.model_name,
            choices=[
                ChatCompletionStreamChoice(
                    index=0,
                    delta=ChatCompletionStreamDelta(),
                    finish_reason="stop",
                )
            ],
        )
        yield _format_sse(final_chunk.model_dump())

        # Send done marker
        yield "data: [DONE]\n\n"

        logger.debug(
            "Streaming complete: request_id=%s, tokens=%d", request_id, total_tokens
        )

    async def stream_completion(
        self,
        prompt: str,
        request_id: str | None = None,
        max_new_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 1.0,
        top_k: int = 50,
        stop: list[str] | None = None,
    ) -> AsyncIterator[str]:
        """Stream a text completion as SSE events.

        Args:
            prompt: Input prompt.
            request_id: Optional request ID.
            max_new_tokens: Max tokens to generate.
            temperature: Sampling temperature.
            top_p: Nucleus sampling probability.
            top_k: Top-k parameter.
            stop: Stop sequences.

        Yields:
            SSE-formatted string chunks.
        """
        if request_id is None:
            request_id = f"cmpl-{uuid.uuid4().hex[:12]}"

        created = int(time.time())
        token_buffer: list[str] = []

        async for token in self.engine.generate_stream(
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            stop=stop,
        ):
            token_buffer.append(token)

            if len(token_buffer) >= self.chunk_size:
                content = "".join(token_buffer)
                token_buffer.clear()

                data = {
                    "id": request_id,
                    "object": "text_completion",
                    "created": created,
                    "model": self.model_name,
                    "choices": [
                        {
                            "index": 0,
                            "text": content,
                            "finish_reason": None,
                        }
                    ],
                }
                yield _format_sse(data)

        if token_buffer:
            content = "".join(token_buffer)
            data = {
                "id": request_id,
                "object": "text_completion",
                "created": created,
                "model": self.model_name,
                "choices": [
                    {
                        "index": 0,
                        "text": content,
                        "finish_reason": None,
                    }
                ],
            }
            yield _format_sse(data)

        final = {
            "id": request_id,
            "object": "text_completion",
            "created": created,
            "model": self.model_name,
            "choices": [
                {
                    "index": 0,
                    "text": "",
                    "finish_reason": "stop",
                }
            ],
        }
        yield _format_sse(final)
        yield "data: [DONE]\n\n"


def _format_sse(data: dict[str, Any]) -> str:
    """Format a data dict as an SSE event string.

    Args:
        data: Dictionary to serialize as JSON.

    Returns:
        SSE-formatted string: 'data: {json}\n\n'
    """
    return f"data: {json.dumps(data)}\n\n"
