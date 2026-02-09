"""Shared test fixtures for the model serving pipeline."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, AsyncIterator, Generator
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from src.config.settings import (
    ModelSettings,
    MonitoringSettings,
    QuantizationSettings,
    ScalingSettings,
    ServingSettings,
    Settings,
)


@pytest.fixture
def settings() -> Settings:
    """Create test settings with safe defaults."""
    return Settings(
        model=ModelSettings(
            model_name_or_path="test-model",
            max_model_len=512,
            torch_dtype="float32",
            device_map="cpu",
        ),
        quantization=QuantizationSettings(
            method="gptq",
            bits=4,
            group_size=128,
            calibration_samples=4,
        ),
        serving=ServingSettings(
            backend="pytorch",
            host="127.0.0.1",
            port=8000,
            max_batch_size=4,
            batch_timeout_ms=10.0,
        ),
        monitoring=MonitoringSettings(
            enable_metrics=True,
            log_level="DEBUG",
        ),
        scaling=ScalingSettings(
            min_replicas=1,
            max_replicas=5,
        ),
    )


@pytest.fixture
def tmp_output_dir(tmp_path: Path) -> Path:
    """Create a temporary output directory for tests."""
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    return output_dir


@pytest.fixture
def mock_tokenizer() -> MagicMock:
    """Create a mock tokenizer."""
    tokenizer = MagicMock()
    tokenizer.encode.return_value = [1, 2, 3, 4, 5]
    tokenizer.decode.return_value = "Generated test output."
    tokenizer.eos_token_id = 2
    tokenizer.pad_token_id = 0
    tokenizer.pad_token = "<pad>"
    tokenizer.eos_token = "</s>"
    tokenizer.vocab_size = 32000
    tokenizer.apply_chat_template.return_value = "Formatted prompt"
    tokenizer.__call__ = MagicMock(return_value={
        "input_ids": MagicMock(),
        "attention_mask": MagicMock(),
    })
    return tokenizer


@pytest.fixture
def mock_model() -> MagicMock:
    """Create a mock model for inference."""
    model = MagicMock()
    model.eval.return_value = model
    model.generate.return_value = MagicMock()
    model.parameters.return_value = iter([])
    model.config = MagicMock()
    return model


@pytest.fixture
def mock_engine() -> AsyncMock:
    """Create a mock inference engine."""
    engine = AsyncMock()
    engine.generate.return_value = "Test generated response."
    engine.get_model_name.return_value = "test-model"
    engine.health_check.return_value = True

    async def mock_stream(*args: Any, **kwargs: Any) -> AsyncIterator[str]:
        for token in ["Hello", " ", "world", "!"]:
            yield token

    engine.generate_stream = mock_stream

    mock_tok = MagicMock()
    mock_tok.encode.return_value = [1, 2, 3]
    mock_tok.decode.return_value = "test"
    mock_tok.eos_token_id = 2
    mock_tok.pad_token_id = 0
    mock_tok.pad_token = "<pad>"
    mock_tok.vocab_size = 32000
    engine.get_tokenizer.return_value = mock_tok

    return engine


@pytest.fixture
def sample_prompts() -> list[str]:
    """Return sample prompts for testing."""
    return [
        "What is machine learning?",
        "Explain Python decorators.",
        "Write a hello world program.",
    ]


@pytest.fixture
def sample_messages() -> list[dict[str, str]]:
    """Return sample chat messages."""
    return [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Hello, how are you?"},
    ]


@pytest.fixture
def test_client() -> Generator[TestClient, None, None]:
    """Create a FastAPI test client with mocked engine."""
    from contextlib import asynccontextmanager

    from fastapi import FastAPI
    from fastapi.middleware.cors import CORSMiddleware

    from src.serving import server

    mock_eng = AsyncMock()
    mock_eng.generate = AsyncMock(return_value="Test response")
    mock_eng.health_check = AsyncMock(return_value=True)
    mock_eng.get_model_name.return_value = "test-model"

    mock_ts = MagicMock()
    mock_ts.count_tokens.return_value = 5
    mock_ts.apply_chat_template.return_value = "formatted prompt"

    mock_settings = MagicMock()
    mock_settings.model.model_name_or_path = "test-model"
    mock_settings.serving.cors_origins = ["*"]

    # Patch the module-level globals so route handlers see mocked objects
    with patch.object(server, "_engine", mock_eng), \
         patch.object(server, "_tokenizer_service", mock_ts), \
         patch.object(server, "_settings", mock_settings), \
         patch.object(server, "_start_time", 0.0), \
         patch.object(server, "_batcher", MagicMock()), \
         patch.object(server, "_stream_handler", MagicMock()):

        # Build the app with a no-op lifespan so it does not try to load
        # a real model or overwrite our patched globals.
        @asynccontextmanager
        async def _noop_lifespan(app: FastAPI):  # type: ignore[override]
            yield

        app = FastAPI(
            title="test",
            lifespan=_noop_lifespan,
        )
        app.add_middleware(
            CORSMiddleware,
            allow_origins=["*"],
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )
        app.include_router(server._build_router())

        with TestClient(app, raise_server_exceptions=False) as client:
            yield client
