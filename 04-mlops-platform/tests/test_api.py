"""
Tests for the FastAPI application.
"""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from src.api.main import create_app


@pytest.fixture
def client() -> TestClient:
    app = create_app()
    return TestClient(app)


class TestHealthEndpoints:
    def test_health(self, client: TestClient) -> None:
        resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "healthy"

    def test_root(self, client: TestClient) -> None:
        resp = client.get("/")
        assert resp.status_code == 200
        assert "Azure ML Operations" in resp.text


class TestExperimentEndpoints:
    def test_create_experiment(self, client: TestClient) -> None:
        resp = client.post("/api/v1/experiments/", json={
            "name": "test-exp",
            "description": "A test experiment",
            "tags": {"team": "ml"},
        })
        assert resp.status_code == 201
        data = resp.json()
        assert data["name"] == "test-exp"
        return data["id"]

    def test_list_experiments(self, client: TestClient) -> None:
        client.post("/api/v1/experiments/", json={"name": "exp-1"})
        client.post("/api/v1/experiments/", json={"name": "exp-2"})
        resp = client.get("/api/v1/experiments/")
        assert resp.status_code == 200
        assert len(resp.json()) >= 2

    def test_get_experiment(self, client: TestClient) -> None:
        create_resp = client.post("/api/v1/experiments/", json={"name": "get-test"})
        exp_id = create_resp.json()["id"]

        resp = client.get(f"/api/v1/experiments/{exp_id}")
        assert resp.status_code == 200
        assert resp.json()["name"] == "get-test"

    def test_delete_experiment(self, client: TestClient) -> None:
        create_resp = client.post("/api/v1/experiments/", json={"name": "delete-me"})
        exp_id = create_resp.json()["id"]

        resp = client.delete(f"/api/v1/experiments/{exp_id}")
        assert resp.status_code == 204

    def test_get_nonexistent(self, client: TestClient) -> None:
        resp = client.get("/api/v1/experiments/nonexistent")
        assert resp.status_code == 404

    def test_create_and_end_run(self, client: TestClient) -> None:
        # Create experiment
        exp_resp = client.post("/api/v1/experiments/", json={"name": "run-test"})
        exp_id = exp_resp.json()["id"]

        # Create run
        run_resp = client.post("/api/v1/experiments/runs", json={
            "experiment_id": exp_id,
            "name": "test-run",
            "tags": {"type": "baseline"},
        })
        assert run_resp.status_code == 201
        run_id = run_resp.json()["id"]

        # Log metric
        metric_resp = client.post(f"/api/v1/experiments/runs/{run_id}/metrics", json={
            "name": "accuracy",
            "value": 0.95,
            "step": 1,
        })
        assert metric_resp.status_code == 200

        # Log param
        param_resp = client.post(f"/api/v1/experiments/runs/{run_id}/params", json={
            "key": "lr",
            "value": 0.01,
        })
        assert param_resp.status_code == 200

        # End run
        end_resp = client.post(f"/api/v1/experiments/runs/{run_id}/end?status=completed")
        assert end_resp.status_code == 200
        assert end_resp.json()["status"] == "completed"


class TestMonitoringEndpoints:
    def test_log_prediction(self, client: TestClient) -> None:
        resp = client.post("/api/v1/monitoring/predictions", json={
            "model_name": "test-model",
            "model_version": "1.0.0",
            "input_data": {"x": 1.0},
            "output": 0.8,
            "latency_ms": 15.0,
        })
        assert resp.status_code == 200

    def test_get_metrics(self, client: TestClient) -> None:
        # Log some predictions first
        for _ in range(5):
            client.post("/api/v1/monitoring/predictions", json={
                "model_name": "metrics-model",
                "model_version": "1.0.0",
                "input_data": {},
                "output": 0.5,
                "latency_ms": 10.0,
            })

        resp = client.get("/api/v1/monitoring/metrics/metrics-model")
        assert resp.status_code == 200

    def test_alerts(self, client: TestClient) -> None:
        resp = client.get("/api/v1/monitoring/alerts")
        assert resp.status_code == 200

    def test_alert_summary(self, client: TestClient) -> None:
        resp = client.get("/api/v1/monitoring/alerts/summary")
        assert resp.status_code == 200
        data = resp.json()
        assert "total" in data


class TestPipelineEndpoints:
    def test_create_pipeline(self, client: TestClient) -> None:
        resp = client.post("/api/v1/pipelines/", json={
            "model_name": "test-model",
            "model_version": "1.0.0",
            "target_stage": "production",
            "deployment_strategy": "blue_green",
        })
        assert resp.status_code == 201
        data = resp.json()
        assert data["state"] == "created"

    def test_list_pipelines(self, client: TestClient) -> None:
        client.post("/api/v1/pipelines/", json={
            "model_name": "model-a",
            "model_version": "1.0.0",
        })
        resp = client.get("/api/v1/pipelines/")
        assert resp.status_code == 200


class TestDatasetEndpoints:
    def test_register_dataset(self, client: TestClient) -> None:
        resp = client.post("/api/v1/datasets/", json={
            "name": "test-dataset",
            "version": "1.0.0",
            "path": "/tmp/data.csv",
            "format": "csv",
            "description": "Test dataset",
        })
        assert resp.status_code == 201
        assert resp.json()["name"] == "test-dataset"

    def test_list_datasets(self, client: TestClient) -> None:
        client.post("/api/v1/datasets/", json={
            "name": "ds-1", "version": "1.0", "path": "/tmp/a.csv",
        })
        resp = client.get("/api/v1/datasets/")
        assert resp.status_code == 200
