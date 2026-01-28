"""LLM client abstraction with OpenAI implementation and streaming support."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, AsyncIterator, Iterator, Optional

from openai import AsyncAzureOpenAI, AsyncOpenAI, AzureOpenAI, OpenAI

from src.config.logging_config import get_logger

logger = get_logger(__name__)


class BaseLLMClient(ABC):
    """Abstract interface for LLM backends."""

    @abstractmethod
    def generate(self, prompt: str, **kwargs: Any) -> str:
        """Generate a completion synchronously.

        Args:
            prompt: The prompt text.

        Returns:
            Generated text.
        """
        ...

    @abstractmethod
    def generate_stream(self, prompt: str, **kwargs: Any) -> Iterator[str]:
        """Generate a streaming completion synchronously.

        Args:
            prompt: The prompt text.

        Yields:
            Text chunks as they are generated.
        """
        ...

    @abstractmethod
    async def agenerate(self, prompt: str, **kwargs: Any) -> str:
        """Generate a completion asynchronously.

        Args:
            prompt: The prompt text.

        Returns:
            Generated text.
        """
        ...

    @abstractmethod
    async def agenerate_stream(self, prompt: str, **kwargs: Any) -> AsyncIterator[str]:
        """Generate a streaming completion asynchronously.

        Args:
            prompt: The prompt text.

        Yields:
            Text chunks as they are generated.
        """
        ...


class OpenAIClient(BaseLLMClient):
    """OpenAI-compatible LLM client."""

    def __init__(
        self,
        api_key: str,
        model: str = "gpt-4o",
        temperature: float = 0.1,
        max_tokens: int = 2048,
        base_url: Optional[str] = None,
        system_prompt: Optional[str] = None,
        azure_endpoint: Optional[str] = None,
        azure_api_version: str = "2024-12-01-preview",
    ) -> None:
        self._model = model
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._system_prompt = system_prompt

        if azure_endpoint:
            self._client = AzureOpenAI(
                api_key=api_key,
                azure_endpoint=azure_endpoint,
                api_version=azure_api_version,
            )
            self._async_client = AsyncAzureOpenAI(
                api_key=api_key,
                azure_endpoint=azure_endpoint,
                api_version=azure_api_version,
            )
            logger.info("azure_openai_client_initialized", model=model, endpoint=azure_endpoint)
        else:
            client_kwargs: dict[str, Any] = {"api_key": api_key}
            if base_url:
                client_kwargs["base_url"] = base_url
            self._client = OpenAI(**client_kwargs)
            self._async_client = AsyncOpenAI(**client_kwargs)
            logger.info("openai_client_initialized", model=model)

    def _build_messages(self, prompt: str, system: Optional[str] = None) -> list[dict[str, str]]:
        messages: list[dict[str, str]] = []
        sys_prompt = system or self._system_prompt
        if sys_prompt:
            messages.append({"role": "system", "content": sys_prompt})
        messages.append({"role": "user", "content": prompt})
        return messages

    def generate(self, prompt: str, **kwargs: Any) -> str:
        messages = self._build_messages(prompt, system=kwargs.get("system"))
        response = self._client.chat.completions.create(
            model=kwargs.get("model", self._model),
            messages=messages,
            temperature=kwargs.get("temperature", self._temperature),
            max_tokens=kwargs.get("max_tokens", self._max_tokens),
        )
        content = response.choices[0].message.content or ""
        logger.info(
            "llm_generate",
            model=self._model,
            prompt_len=len(prompt),
            response_len=len(content),
            usage_prompt=response.usage.prompt_tokens if response.usage else 0,
            usage_completion=response.usage.completion_tokens if response.usage else 0,
        )
        return content

    def generate_stream(self, prompt: str, **kwargs: Any) -> Iterator[str]:
        messages = self._build_messages(prompt, system=kwargs.get("system"))
        stream = self._client.chat.completions.create(
            model=kwargs.get("model", self._model),
            messages=messages,
            temperature=kwargs.get("temperature", self._temperature),
            max_tokens=kwargs.get("max_tokens", self._max_tokens),
            stream=True,
        )
        for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content

    async def agenerate(self, prompt: str, **kwargs: Any) -> str:
        messages = self._build_messages(prompt, system=kwargs.get("system"))
        response = await self._async_client.chat.completions.create(
            model=kwargs.get("model", self._model),
            messages=messages,
            temperature=kwargs.get("temperature", self._temperature),
            max_tokens=kwargs.get("max_tokens", self._max_tokens),
        )
        content = response.choices[0].message.content or ""
        return content

    async def agenerate_stream(self, prompt: str, **kwargs: Any) -> AsyncIterator[str]:
        messages = self._build_messages(prompt, system=kwargs.get("system"))
        stream = await self._async_client.chat.completions.create(
            model=kwargs.get("model", self._model),
            messages=messages,
            temperature=kwargs.get("temperature", self._temperature),
            max_tokens=kwargs.get("max_tokens", self._max_tokens),
            stream=True,
        )
        async for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content
