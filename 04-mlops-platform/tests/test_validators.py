"""
Tests for model validators and evaluator.
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pytest

from src.cicd.validators import (
    BiasValidator,
    ModelFormatValidator,
    PerformanceValidator,
    SchemaValidator,
    ValidationSuite,
)
from src.cicd.evaluator import ModelEvaluator


class TestModelFormatValidator:
    def test_missing_file(self) -> None:
        validator = ModelFormatValidator()
        result = validator.validate("/nonexistent/model.pt")
        assert not result.passed

    def test_empty_file(self, tmp_dir: str) -> None:
        path = os.path.join(tmp_dir, "empty.pt")
        Path(path).touch()
        validator = ModelFormatValidator()
        result = validator.validate(path)
        assert not result.passed

    def test_valid_file(self, tmp_dir: str) -> None:
        path = os.path.join(tmp_dir, "model.pkl")
        Path(path).write_bytes(b"fake model content")
        validator = ModelFormatValidator()
        result = validator.validate(path)
        assert result.passed
        assert result.details["format"] == "sklearn"


class TestSchemaValidator:
    def test_no_schema(self) -> None:
        validator = SchemaValidator()
        result = validator.validate("", input_schema=None, output_schema=None)
        assert result.passed  # No schema = pass with warning
        assert len(result.warnings) > 0

    def test_valid_schema(self) -> None:
        validator = SchemaValidator()
        result = validator.validate(
            "",
            input_schema={"type": "object", "properties": {"x": {"type": "number"}}},
            output_schema={"type": "number"},
        )
        assert result.passed

    def test_invalid_schema(self) -> None:
        validator = SchemaValidator()
        result = validator.validate("", input_schema={"no_type": True})
        assert not result.passed


class TestPerformanceValidator:
    def test_above_threshold(self) -> None:
        validator = PerformanceValidator()
        result = validator.validate(
            "",
            metrics={"accuracy": 0.95, "f1": 0.92},
            thresholds={"accuracy": 0.90, "f1": 0.85},
        )
        assert result.passed

    def test_below_threshold(self) -> None:
        validator = PerformanceValidator()
        result = validator.validate(
            "",
            metrics={"accuracy": 0.80},
            thresholds={"accuracy": 0.90},
        )
        assert not result.passed

    def test_regression_detection(self) -> None:
        validator = PerformanceValidator()
        result = validator.validate(
            "",
            metrics={"accuracy": 0.85},
            baseline_metrics={"accuracy": 0.95},
            regression_tolerance=0.05,
        )
        assert not result.passed

    def test_no_metrics(self) -> None:
        validator = PerformanceValidator()
        result = validator.validate("", metrics={})
        assert not result.passed


class TestBiasValidator:
    def test_fair_model(self) -> None:
        validator = BiasValidator()
        result = validator.validate(
            "",
            predictions=[0.6, 0.7, 0.6, 0.7, 0.6, 0.7, 0.6, 0.7],
            protected_attribute=[0, 0, 0, 0, 1, 1, 1, 1],
            max_disparity=0.2,
        )
        assert result.passed

    def test_biased_model(self) -> None:
        validator = BiasValidator()
        result = validator.validate(
            "",
            predictions=[0.9, 0.9, 0.9, 0.9, 0.1, 0.1, 0.1, 0.1],
            protected_attribute=[0, 0, 0, 0, 1, 1, 1, 1],
            max_disparity=0.2,
        )
        assert not result.passed


class TestValidationSuite:
    def test_run_all(self, tmp_dir: str) -> None:
        path = os.path.join(tmp_dir, "model.pkl")
        Path(path).write_bytes(b"fake model")

        suite = ValidationSuite()
        suite.add_default_validators()

        results = suite.run_all(
            path,
            metrics={"accuracy": 0.95},
            thresholds={"accuracy": 0.90},
            input_schema={"type": "object"},
        )
        assert len(results) == 4
        assert ValidationSuite.aggregate_score(results) > 0

    def test_all_passed(self) -> None:
        from src.cicd.validators import ValidationResult
        results = [
            ValidationResult(validator_name="a", passed=True),
            ValidationResult(validator_name="b", passed=True),
        ]
        assert ValidationSuite.all_passed(results) is True

        results.append(ValidationResult(validator_name="c", passed=False))
        assert ValidationSuite.all_passed(results) is False


class TestModelEvaluator:
    def test_evaluate_passing(self) -> None:
        evaluator = ModelEvaluator(regression_tolerance=0.05)
        report = evaluator.evaluate(
            model_name="model",
            model_version="1.0.0",
            metrics={"accuracy": 0.95, "f1": 0.92},
            thresholds={"accuracy": 0.90},
        )
        assert report.overall_passed
        assert not report.regression_detected

    def test_evaluate_with_regression(self) -> None:
        evaluator = ModelEvaluator(regression_tolerance=0.05)
        report = evaluator.evaluate(
            model_name="model",
            model_version="2.0.0",
            metrics={"accuracy": 0.80},
            baseline_metrics={"accuracy": 0.95},
            baseline_version="1.0.0",
        )
        assert report.regression_detected
        assert not report.overall_passed
        assert len(report.regressed_metrics) == 1

    def test_compare_versions(self) -> None:
        evaluator = ModelEvaluator()
        evaluator.evaluate("model", "1.0.0", {"accuracy": 0.90, "loss": 0.1})
        evaluator.evaluate("model", "2.0.0", {"accuracy": 0.95, "loss": 0.05})

        comparison = evaluator.compare_versions("model", "1.0.0", "2.0.0")
        assert "metrics" in comparison
        assert "accuracy" in comparison["metrics"]
