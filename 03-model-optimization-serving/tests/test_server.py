"""Tests for the FastAPI server endpoints."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from src.serving.request_models import (
    ChatCompletionChoice,
    ChatCompletionResponse,
    ChatMessage,
    CompletionChoice,
    CompletionResponse,
    ErrorResponse,
    HealthResponse,
    ModelListResponse,
    Role,
    Usage,
)


class TestRequestModels:
    """Tests for Pydantic request/response models."""

    def test_chat_message(self) -> None:
        msg = ChatMessage(role=Role.USER, content="Hello")
        assert msg.role == Role.USER
        assert msg.content == "Hello"

    def test_chat_completion_response(self) -> None:
        response = ChatCompletionResponse(
            model="test-model",
            choices=[
                ChatCompletionChoice(
                    index=0,
                    message=ChatMessage(role=Role.ASSISTANT, content="Hi!"),
                    finish_reason="stop",
                )
            ],
            usage=Usage(
                prompt_tokens=5,
                completion_tokens=3,
                total_tokens=8,
            ),
        )
        assert response.object == "chat.completion"
        assert len(response.choices) == 1
        assert response.usage.total_tokens == 8
        assert response.id.startswith("chatcmpl-")

    def test_completion_response(self) -> None:
        response = CompletionResponse(
            model="test-model",
            choices=[
                CompletionChoice(
                    index=0,
                    text="Completed text.",
                    finish_reason="stop",
                )
            ],
            usage=Usage(
                prompt_tokens=5,
                completion_tokens=3,
                total_tokens=8,
            ),
        )
        assert response.object == "text_completion"
        assert response.id.startswith("cmpl-")

    def test_model_list_response(self) -> None:
        from src.serving.request_models import ModelInfo

        response = ModelListResponse(
            data=[ModelInfo(id="test-model", owned_by="local")]
        )
        assert response.object == "list"
        assert len(response.data) == 1

    def test_health_response(self) -> None:
        response = HealthResponse(
            status="healthy",
            model_loaded=True,
            uptime_seconds=100.0,
            version="1.0.0",
            gpu_available=False,
        )
        assert response.status == "healthy"


class TestLivenessEndpoint:
    """Tests for the /live endpoint."""

    def test_liveness(self, test_client: TestClient) -> None:
        response = test_client.get("/live")
        assert response.status_code == 200
        assert response.json()["alive"] is True


class TestModelsEndpoint:
    """Tests for the /v1/models endpoint."""

    def test_list_models(self, test_client: TestClient) -> None:
        response = test_client.get("/v1/models")
        assert response.status_code == 200
        data = response.json()
        assert data["object"] == "list"
        assert len(data["data"]) >= 1


class TestChatCompletionsEndpoint:
    """Tests for the /v1/chat/completions endpoint."""

    def test_chat_completion_basic(self, test_client: TestClient) -> None:
        payload = {
            "model": "test-model",
            "messages": [
                {"role": "user", "content": "Hello"}
            ],
            "max_tokens": 64,
        }
        response = test_client.post("/v1/chat/completions", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert "choices" in data
        assert "usage" in data

    def test_chat_completion_with_system(self, test_client: TestClient) -> None:
        payload = {
            "model": "test-model",
            "messages": [
                {"role": "system", "content": "You are helpful."},
                {"role": "user", "content": "Hi"},
            ],
        }
        response = test_client.post("/v1/chat/completions", json=payload)
        assert response.status_code == 200


class TestCompletionsEndpoint:
    """Tests for the /v1/completions endpoint."""

    def test_completion_basic(self, test_client: TestClient) -> None:
        payload = {
            "model": "test-model",
            "prompt": "Once upon a time",
            "max_tokens": 64,
        }
        response = test_client.post("/v1/completions", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert "choices" in data
