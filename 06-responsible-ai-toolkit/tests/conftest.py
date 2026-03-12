"""Shared test fixtures for the Responsible AI Toolkit."""

from __future__ import annotations

import numpy as np
import pytest


@pytest.fixture
def sample_texts() -> list[str]:
    """Sample texts for testing."""
    return [
        "This is a perfectly normal sentence.",
        "I love this beautiful day.",
        "The weather is nice today.",
        "This is terrible and awful.",
        "You are an amazing person.",
    ]


@pytest.fixture
def sample_predictions() -> list[int]:
    """Sample binary predictions."""
    return [1, 0, 1, 1, 0, 1, 0, 0, 1, 1]


@pytest.fixture
def sample_labels() -> list[int]:
    """Sample binary ground-truth labels."""
    return [1, 0, 1, 0, 0, 1, 1, 0, 1, 0]


@pytest.fixture
def sample_groups() -> list[str]:
    """Sample group memberships."""
    return ["A", "A", "A", "A", "A", "B", "B", "B", "B", "B"]


@pytest.fixture
def sample_scores() -> list[float]:
    """Sample continuous prediction scores."""
    return [0.9, 0.2, 0.8, 0.7, 0.3, 0.85, 0.4, 0.25, 0.75, 0.6]


@pytest.fixture
def mock_predict_fn():
    """Mock prediction function returning random probabilities."""

    def predict(texts: list[str]) -> np.ndarray:
        rng = np.random.default_rng(42)
        return rng.random((len(texts), 2))

    return predict


@pytest.fixture
def mock_generate_fn():
    """Mock text generation function."""

    def generate(prompt: str) -> str:
        return f"Generated response to: {prompt[:50]}"

    return generate


@pytest.fixture
def mock_scoring_fn():
    """Mock scoring function returning a float."""

    def score(text: str) -> float:
        rng = np.random.default_rng(hash(text) % (2**31))
        return float(rng.random())

    return score
