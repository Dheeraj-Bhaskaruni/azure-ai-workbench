"""Azure OpenAI async client factory with function-calling support."""

from __future__ import annotations

from functools import lru_cache
from typing import Optional

from openai import AsyncAzureOpenAI

from src.config.settings import get_settings


def get_openai_client() -> AsyncAzureOpenAI:
    """Create and return an AsyncAzureOpenAI client.

    Raises RuntimeError if Azure OpenAI is not configured.
    """
    settings = get_settings()
    if not settings.azure_configured:
        raise RuntimeError(
            "Azure OpenAI not configured. Set AZURE_OPENAI_ENDPOINT and AZURE_OPENAI_API_KEY."
        )
    return AsyncAzureOpenAI(
        azure_endpoint=settings.azure_openai_endpoint,  # type: ignore[arg-type]
        api_key=settings.azure_openai_api_key.get_secret_value(),  # type: ignore[union-attr]
        api_version=settings.azure_openai_api_version,
    )
