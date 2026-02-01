"""API endpoint tests using FastAPI TestClient."""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from src.api.dependencies import ServiceContainer, get_container, reset_container
from src.api.main import create_app
from src.generation.chain import RAGResponse
from src.vectorstore.base import SearchResult
from tests.conftest import MockEmbeddingService, MockLLMClient, MockVectorStore


@pytest.fixture
def mock_container() -> ServiceContainer:
    """Create a ServiceContainer with mocked dependencies."""
    container = ServiceContainer.__new__(ServiceContainer)

    mock_vs = MockVectorStore()
    mock_vs.create_collection("products", 384)
    mock_vs.add(
        "products",
        ids=["c1"],
        embeddings=[[0.1] * 384],
        documents=["Test product content"],
        metadatas=[{"source": "test.pdf"}],
    )

    container._settings = MagicMock()
    container._settings.app_name = "Test RAG"
    container._settings.app_version = "1.0.0-test"
    container._settings.cors_origins = ["*"]
    container._settings.rate_limit_requests = 100
    container._settings.rate_limit_window = 60
    container._settings.api_key = None
    container._settings.debug = True
    container._settings.log_level = "DEBUG"

    container._vector_store = mock_vs
    container._embedding_service = MockEmbeddingService()
    container._llm_client = MockLLMClient()
    container._embedding_cache = MagicMock()
    container._embedding_cache.ping.return_value = True

    # Mock prompt manager
    from src.generation.prompt_manager import PromptTemplate

    mock_pm = MagicMock()
    mock_tpl = PromptTemplate(
        name="qa", version="1.0",
        system_prompt="You are a helpful assistant.",
        user_prompt="Context: {{ context }}\nQuestion: {{ query }}",
    )
    mock_pm.get.return_value = mock_tpl
    container._prompt_manager = mock_pm
    container._guardrails = None
    container._reranker = None
    container._retriever = None
    container._rag_chain = None

    return container


@pytest.fixture
def client(mock_container: ServiceContainer) -> TestClient:
    """Create a test client with mocked dependencies."""
    with patch("src.api.dependencies.get_container", return_value=mock_container), \
         patch("src.api.main.get_container", return_value=mock_container), \
         patch("src.api.main.get_settings") as mock_settings:
        mock_settings.return_value = mock_container._settings
        app = create_app()
        # Use FastAPI dependency overrides so Depends(get_container) returns the mock
        app.dependency_overrides[get_container] = lambda: mock_container
        yield TestClient(app)
    reset_container()


class TestHealthEndpoint:
    def test_health_check(self, client: TestClient) -> None:
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert "status" in data
        assert "version" in data


class TestQueryEndpoint:
    def test_query_basic(self, client: TestClient, mock_container: ServiceContainer) -> None:
        mock_response = RAGResponse(
            answer="Test answer [1].",
            sources=[SearchResult(id="c1", content="Test content", score=0.9, metadata={"source": "test.pdf"})],
            citations=[],
        )

        with patch.object(type(mock_container), "rag_chain", new_callable=lambda: property(lambda self: MagicMock(run=MagicMock(return_value=mock_response)))):
            response = client.post("/api/v1/query", json={"query": "What is the product?"})
            assert response.status_code == 200
            data = response.json()
            assert "answer" in data

    def test_query_empty_query(self, client: TestClient) -> None:
        response = client.post("/api/v1/query", json={"query": ""})
        assert response.status_code == 422  # Validation error


class TestCollectionsEndpoint:
    def test_create_collection(self, client: TestClient) -> None:
        response = client.post(
            "/api/v1/collections",
            json={"name": "test_collection", "dimension": 384},
        )
        assert response.status_code == 201
        data = response.json()
        assert data["name"] == "test_collection"

    def test_list_collections(self, client: TestClient) -> None:
        response = client.get("/api/v1/collections")
        assert response.status_code == 200
        data = response.json()
        assert "collections" in data

    def test_delete_collection(self, client: TestClient) -> None:
        # Create first
        client.post("/api/v1/collections", json={"name": "to_delete", "dimension": 384})
        response = client.delete("/api/v1/collections/to_delete")
        assert response.status_code == 204


class TestDocumentsEndpoint:
    def test_list_documents(self, client: TestClient) -> None:
        response = client.get("/api/v1/documents?collection=products")
        assert response.status_code == 200
        data = response.json()
        assert "total" in data
