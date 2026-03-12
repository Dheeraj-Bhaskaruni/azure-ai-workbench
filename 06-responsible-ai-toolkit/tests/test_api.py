"""Tests for the FastAPI application."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from src.api.main import create_app


@pytest.fixture
def client():
    """Create a test client."""
    app = create_app()
    return TestClient(app)


class TestHealthEndpoints:
    """Tests for health and root endpoints."""

    def test_health(self, client):
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert "components" in data

    def test_root(self, client):
        response = client.get("/")
        assert response.status_code == 200
        data = response.json()
        assert "name" in data
        assert "modules" in data


class TestComplianceEndpoints:
    """Tests for compliance API endpoints."""

    def test_generate_audit(self, client):
        response = client.post(
            "/api/v1/compliance/audit",
            json={"model_name": "test-model", "framework": "eu_ai_act"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["framework"] == "eu_ai_act"
        assert data["model_name"] == "test-model"
        assert "items" in data

    def test_generate_audit_invalid_framework(self, client):
        response = client.post(
            "/api/v1/compliance/audit",
            json={"model_name": "test", "framework": "invalid"},
        )
        assert response.status_code == 400

    def test_risk_assessment(self, client):
        response = client.post(
            "/api/v1/compliance/risk-assessment",
            json={
                "system_name": "Test AI",
                "use_case": "Customer support",
                "domain": "retail",
            },
        )
        assert response.status_code == 200
        data = response.json()
        assert "overall_risk_level" in data
        assert "dimension_assessments" in data

    def test_model_card(self, client):
        response = client.post(
            "/api/v1/compliance/model-card",
            json={
                "name": "TestModel",
                "version": "1.0",
                "description": "A test model.",
            },
        )
        assert response.status_code == 200
        data = response.json()
        assert "TestModel" in data["content"]

    def test_list_frameworks(self, client):
        response = client.get("/api/v1/compliance/frameworks")
        assert response.status_code == 200
        data = response.json()
        assert len(data["frameworks"]) == 3


class TestBiasEndpoints:
    """Tests for bias API endpoints."""

    def test_fairness_metrics(self, client):
        response = client.post(
            "/api/v1/bias/fairness",
            json={
                "predictions": [1, 0, 1, 1, 0, 1, 0, 0],
                "labels": [1, 0, 1, 0, 0, 1, 1, 0],
                "groups": ["A", "A", "A", "A", "B", "B", "B", "B"],
            },
        )
        assert response.status_code == 200
        data = response.json()
        assert "statistical_parity" in data["metrics"]
        assert "disparate_impact" in data["metrics"]

    def test_demographic_analysis(self, client):
        response = client.post(
            "/api/v1/bias/demographic",
            json={
                "predictions": [1, 0, 1, 0, 1, 0],
                "labels": [1, 1, 0, 0, 1, 0],
                "groups": ["A", "A", "A", "B", "B", "B"],
                "attribute_name": "test_group",
            },
        )
        assert response.status_code == 200
        data = response.json()
        assert data["attribute"] == "test_group"


class TestRedTeamEndpoints:
    """Tests for red team API endpoints."""

    def test_generate_attacks(self, client):
        response = client.post(
            "/api/v1/red-team/generate",
            json={"target_behavior": "test", "num_attacks": 5},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["total_attacks"] > 0
        assert len(data["attacks"]) > 0

    def test_get_library(self, client):
        response = client.get("/api/v1/red-team/library")
        assert response.status_code == 200
        data = response.json()
        assert "total_attacks" in data

    def test_defense_test(self, client):
        response = client.post(
            "/api/v1/red-team/defense-test",
            json={"test_sanitizer": True},
        )
        assert response.status_code == 200
        data = response.json()
        assert "overall_block_rate" in data


class TestExplainabilityEndpoints:
    """Tests for explainability API endpoints."""

    def test_chain_of_thought(self, client):
        response = client.post(
            "/api/v1/explainability/chain-of-thought",
            json={"text": "Step 1: Given X. Step 2: Therefore Y. Step 3: We conclude Z."},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["num_steps"] >= 2
        assert "steps" in data

    def test_list_methods(self, client):
        response = client.get("/api/v1/explainability/methods")
        assert response.status_code == 200
        data = response.json()
        assert "attribution_methods" in data
