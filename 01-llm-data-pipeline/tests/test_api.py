"""API endpoint tests."""

import pytest
from fastapi.testclient import TestClient

from src.api.main import app

client = TestClient(app)


def test_health_check():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_create_dataset():
    response = client.post("/api/v1/datasets/", json={
        "name": "test-dataset",
        "description": "A test dataset",
        "tags": ["test"],
    })
    assert response.status_code == 200
    data = response.json()
    assert data["name"] == "test-dataset"


def test_list_datasets():
    response = client.get("/api/v1/datasets/")
    assert response.status_code == 200
    data = response.json()
    assert "datasets" in data
    assert "total" in data


def test_trigger_evaluation():
    response = client.post("/api/v1/evaluations/run", json={
        "model_name": "test-model",
        "benchmark_names": ["qa", "summarization"],
    })
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "running"
    assert data["model_name"] == "test-model"


def test_trigger_pipeline():
    response = client.post("/api/v1/pipelines/run", json={
        "pipeline_type": "full",
    })
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "running"


def test_pipeline_history():
    response = client.get("/api/v1/pipelines/history")
    assert response.status_code == 200
    data = response.json()
    assert "runs" in data
