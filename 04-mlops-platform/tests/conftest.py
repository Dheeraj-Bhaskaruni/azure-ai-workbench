"""
Shared test fixtures for the MLOps Platform.
"""
from __future__ import annotations

import os
import tempfile
from typing import Generator

import pytest

from src.config.settings import Settings, reset_settings
from src.tracking.models import Experiment, Run, RunStatus
from src.registry.registry import ModelRegistry, Base
from src.monitoring.collector import MetricsCollector
from src.monitoring.alerter import AlertManager
from src.cicd.pipeline import PipelineOrchestrator, PipelineConfig


@pytest.fixture(autouse=True)
def reset_settings_fixture() -> Generator[None, None, None]:
    """Reset settings between tests."""
    reset_settings()
    yield
    reset_settings()


@pytest.fixture
def settings() -> Settings:
    """Create test settings."""
    return Settings(
        environment="development",
        debug=True,
        log_level="DEBUG",
        secret_key="test-secret",
    )


@pytest.fixture
def tmp_dir() -> Generator[str, None, None]:
    """Provide a temporary directory."""
    with tempfile.TemporaryDirectory() as d:
        yield d


@pytest.fixture
def sample_experiment() -> Experiment:
    """Create a sample experiment with runs."""
    exp = Experiment(name="test-experiment", description="A test experiment", tags={"team": "ml"})

    run1 = exp.create_run(name="run-1")
    run1.start()
    run1.log_params({"learning_rate": 0.01, "batch_size": 32, "epochs": 10})
    run1.log_metric("accuracy", 0.85, step=1)
    run1.log_metric("accuracy", 0.90, step=2)
    run1.log_metric("loss", 0.3, step=1)
    run1.log_metric("loss", 0.2, step=2)
    run1.complete()

    run2 = exp.create_run(name="run-2")
    run2.start()
    run2.log_params({"learning_rate": 0.001, "batch_size": 64, "epochs": 20})
    run2.log_metric("accuracy", 0.88, step=1)
    run2.log_metric("accuracy", 0.93, step=2)
    run2.log_metric("loss", 0.25, step=1)
    run2.log_metric("loss", 0.15, step=2)
    run2.complete()

    return exp


@pytest.fixture
def db_registry(tmp_dir: str) -> ModelRegistry:
    """Create an in-memory model registry."""
    db_path = os.path.join(tmp_dir, "test.db")
    return ModelRegistry(f"sqlite:///{db_path}")


@pytest.fixture
def metrics_collector() -> MetricsCollector:
    """Create a metrics collector."""
    return MetricsCollector(max_records=1000)


@pytest.fixture
def alert_manager() -> AlertManager:
    """Create an alert manager."""
    return AlertManager(cooldown_seconds=60)


@pytest.fixture
def pipeline_orchestrator() -> PipelineOrchestrator:
    """Create a pipeline orchestrator."""
    return PipelineOrchestrator()
