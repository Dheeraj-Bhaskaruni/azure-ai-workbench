"""
Model validators for CI/CD pipelines.
Validates model format, schema, performance, and bias.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional

from src.config.logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class ValidationResult:
    """Result of a validation check."""
    validator_name: str
    passed: bool
    score: float = 1.0
    message: str = ""
    details: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


class ModelValidator(ABC):
    """Abstract base class for model validators."""

    @property
    @abstractmethod
    def name(self) -> str:
        ...

    @abstractmethod
    def validate(self, model_path: str, **kwargs: Any) -> ValidationResult:
        ...


class ModelFormatValidator(ModelValidator):
    """
    Validates model file format and integrity.
    Supports ONNX, SavedModel, PyTorch, scikit-learn, etc.
    """

    SUPPORTED_FORMATS = {
        ".onnx": "onnx",
        ".pt": "pytorch",
        ".pth": "pytorch",
        ".h5": "tensorflow",
        ".pb": "tensorflow",
        ".pkl": "sklearn",
        ".joblib": "sklearn",
        ".pmml": "pmml",
        ".mlmodel": "coreml",
    }

    @property
    def name(self) -> str:
        return "model_format"

    def validate(self, model_path: str, **kwargs: Any) -> ValidationResult:
        import os
        from pathlib import Path

        path = Path(model_path)

        if not path.exists():
            return ValidationResult(
                validator_name=self.name,
                passed=False,
                score=0.0,
                message=f"Model file not found: {model_path}",
            )

        # Check file size
        size = os.path.getsize(model_path)
        if size == 0:
            return ValidationResult(
                validator_name=self.name,
                passed=False,
                score=0.0,
                message="Model file is empty",
            )

        # Check format
        suffix = path.suffix.lower()
        expected_format = kwargs.get("expected_format")
        detected_format = self.SUPPORTED_FORMATS.get(suffix, "unknown")

        warnings: list[str] = []
        if detected_format == "unknown":
            warnings.append(f"Unrecognized model format: {suffix}")

        if expected_format and detected_format != expected_format:
            return ValidationResult(
                validator_name=self.name,
                passed=False,
                score=0.0,
                message=f"Expected format {expected_format}, detected {detected_format}",
                details={"detected_format": detected_format, "file_size": size},
            )

        # Try loading based on format
        loadable = self._try_load(model_path, detected_format)

        return ValidationResult(
            validator_name=self.name,
            passed=True,
            score=1.0 if loadable else 0.8,
            message=f"Model format validated: {detected_format}",
            details={"format": detected_format, "file_size": size, "loadable": loadable},
            warnings=warnings,
        )

    def _try_load(self, path: str, fmt: str) -> bool:
        """Attempt to load the model to verify integrity."""
        try:
            if fmt == "sklearn":
                import joblib
                joblib.load(path)
                return True
            elif fmt == "pytorch":
                import torch
                torch.load(path, map_location="cpu", weights_only=True)
                return True
            elif fmt == "onnx":
                import onnx
                model = onnx.load(path)
                onnx.checker.check_model(model)
                return True
        except Exception as e:
            logger.warning("Model load check failed", format=fmt, error=str(e))
        return False


class SchemaValidator(ModelValidator):
    """Validates model input/output schemas."""

    @property
    def name(self) -> str:
        return "schema"

    def validate(self, model_path: str, **kwargs: Any) -> ValidationResult:
        input_schema: Optional[dict] = kwargs.get("input_schema")
        output_schema: Optional[dict] = kwargs.get("output_schema")
        sample_input: Optional[Any] = kwargs.get("sample_input")
        sample_output: Optional[Any] = kwargs.get("sample_output")

        if not input_schema and not output_schema:
            return ValidationResult(
                validator_name=self.name,
                passed=True,
                score=0.5,
                message="No schema provided for validation",
                warnings=["No input/output schema specified"],
            )

        issues: list[str] = []
        warnings: list[str] = []

        # Validate input schema structure
        if input_schema:
            if "type" not in input_schema:
                issues.append("Input schema missing 'type' field")
            if input_schema.get("type") == "object" and "properties" not in input_schema:
                warnings.append("Input schema of type 'object' has no 'properties'")

        # Validate output schema structure
        if output_schema:
            if "type" not in output_schema:
                issues.append("Output schema missing 'type' field")

        # Validate sample data against schema
        if sample_input and input_schema:
            input_valid = self._validate_against_schema(sample_input, input_schema)
            if not input_valid:
                issues.append("Sample input does not match input schema")

        if sample_output and output_schema:
            output_valid = self._validate_against_schema(sample_output, output_schema)
            if not output_valid:
                issues.append("Sample output does not match output schema")

        passed = len(issues) == 0
        score = 1.0 - (len(issues) * 0.25)

        return ValidationResult(
            validator_name=self.name,
            passed=passed,
            score=max(0.0, score),
            message="Schema validation passed" if passed else "; ".join(issues),
            details={"input_schema": input_schema, "output_schema": output_schema, "issues": issues},
            warnings=warnings,
        )

    def _validate_against_schema(self, data: Any, schema: dict) -> bool:
        """Simple schema validation."""
        schema_type = schema.get("type", "")
        if schema_type == "object" and isinstance(data, dict):
            return True
        if schema_type == "array" and isinstance(data, (list, tuple)):
            return True
        if schema_type == "number" and isinstance(data, (int, float)):
            return True
        if schema_type == "string" and isinstance(data, str):
            return True
        return False


class PerformanceValidator(ModelValidator):
    """Validates model performance against thresholds."""

    @property
    def name(self) -> str:
        return "performance"

    def validate(self, model_path: str, **kwargs: Any) -> ValidationResult:
        metrics: dict[str, float] = kwargs.get("metrics", {})
        thresholds: dict[str, float] = kwargs.get("thresholds", {})
        baseline_metrics: dict[str, float] = kwargs.get("baseline_metrics", {})
        regression_tolerance: float = kwargs.get("regression_tolerance", 0.05)

        if not metrics:
            return ValidationResult(
                validator_name=self.name,
                passed=False,
                score=0.0,
                message="No metrics provided for performance validation",
            )

        issues: list[str] = []
        warnings: list[str] = []
        details: dict[str, Any] = {"metrics": metrics}

        # Check against absolute thresholds
        for metric_name, threshold in thresholds.items():
            if metric_name in metrics:
                value = metrics[metric_name]
                # Assume higher is better for common metrics
                higher_is_better = metric_name in {"accuracy", "f1", "precision", "recall", "auc", "r2"}
                if higher_is_better and value < threshold:
                    issues.append(f"{metric_name}={value:.4f} below threshold {threshold:.4f}")
                elif not higher_is_better and value > threshold:
                    issues.append(f"{metric_name}={value:.4f} above threshold {threshold:.4f}")

        # Check for regression against baseline
        for metric_name, baseline_value in baseline_metrics.items():
            if metric_name in metrics:
                value = metrics[metric_name]
                higher_is_better = metric_name in {"accuracy", "f1", "precision", "recall", "auc", "r2"}
                if higher_is_better:
                    drop = baseline_value - value
                    if drop > regression_tolerance:
                        issues.append(
                            f"{metric_name} regressed by {drop:.4f} "
                            f"(baseline={baseline_value:.4f}, current={value:.4f})"
                        )
                else:
                    increase = value - baseline_value
                    if increase > regression_tolerance:
                        issues.append(
                            f"{metric_name} increased by {increase:.4f} "
                            f"(baseline={baseline_value:.4f}, current={value:.4f})"
                        )

        passed = len(issues) == 0
        score = 1.0 - (len(issues) * 0.2)

        return ValidationResult(
            validator_name=self.name,
            passed=passed,
            score=max(0.0, score),
            message="Performance validation passed" if passed else "; ".join(issues),
            details=details,
            warnings=warnings,
        )


class BiasValidator(ModelValidator):
    """Validates model fairness across protected groups."""

    @property
    def name(self) -> str:
        return "bias"

    def validate(self, model_path: str, **kwargs: Any) -> ValidationResult:
        predictions: Optional[list] = kwargs.get("predictions")
        labels: Optional[list] = kwargs.get("labels")
        protected_attribute: Optional[list] = kwargs.get("protected_attribute")
        max_disparity: float = kwargs.get("max_disparity", 0.2)

        if not predictions or not protected_attribute:
            return ValidationResult(
                validator_name=self.name,
                passed=True,
                score=0.5,
                message="Insufficient data for bias validation",
                warnings=["No predictions or protected attributes provided"],
            )

        # Compute demographic parity
        groups: dict[Any, list[float]] = {}
        for pred, group in zip(predictions, protected_attribute):
            groups.setdefault(group, []).append(float(pred))

        group_rates: dict[str, float] = {}
        for group, preds in groups.items():
            positive_rate = sum(1 for p in preds if p > 0.5) / len(preds) if preds else 0.0
            group_rates[str(group)] = positive_rate

        # Compute disparity
        if len(group_rates) >= 2:
            rates = list(group_rates.values())
            disparity = max(rates) - min(rates)
        else:
            disparity = 0.0

        passed = disparity <= max_disparity
        issues: list[str] = []
        if not passed:
            issues.append(f"Demographic parity disparity {disparity:.4f} exceeds threshold {max_disparity:.4f}")

        # Compute equalized odds if labels available
        equalized_odds_diff = None
        if labels:
            eq_odds = self._compute_equalized_odds(predictions, labels, protected_attribute)
            equalized_odds_diff = eq_odds
            if eq_odds > max_disparity:
                issues.append(f"Equalized odds difference {eq_odds:.4f} exceeds threshold {max_disparity:.4f}")
                passed = False

        return ValidationResult(
            validator_name=self.name,
            passed=passed,
            score=max(0.0, 1.0 - disparity),
            message="Bias validation passed" if passed else "; ".join(issues),
            details={
                "group_rates": group_rates,
                "demographic_parity_disparity": disparity,
                "equalized_odds_diff": equalized_odds_diff,
                "max_disparity": max_disparity,
            },
        )

    def _compute_equalized_odds(self, predictions: list, labels: list, protected: list) -> float:
        """Compute equalized odds difference between groups."""
        groups: dict[Any, dict[str, list]] = {}
        for pred, label, group in zip(predictions, labels, protected):
            if group not in groups:
                groups[group] = {"tp": [], "fp": [], "fn": [], "tn": []}
            pred_pos = float(pred) > 0.5
            label_pos = float(label) > 0.5
            if pred_pos and label_pos:
                groups[group]["tp"].append(1)
            elif pred_pos and not label_pos:
                groups[group]["fp"].append(1)
            elif not pred_pos and label_pos:
                groups[group]["fn"].append(1)
            else:
                groups[group]["tn"].append(1)

        tpr_by_group: list[float] = []
        fpr_by_group: list[float] = []
        for g, counts in groups.items():
            tp = len(counts["tp"])
            fn = len(counts["fn"])
            fp = len(counts["fp"])
            tn = len(counts["tn"])
            tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
            tpr_by_group.append(tpr)
            fpr_by_group.append(fpr)

        tpr_diff = max(tpr_by_group) - min(tpr_by_group) if tpr_by_group else 0.0
        fpr_diff = max(fpr_by_group) - min(fpr_by_group) if fpr_by_group else 0.0
        return max(tpr_diff, fpr_diff)


class ValidationSuite:
    """Runs a suite of validators and aggregates results."""

    def __init__(self) -> None:
        self._validators: list[ModelValidator] = []

    def add_validator(self, validator: ModelValidator) -> None:
        self._validators.append(validator)

    def add_default_validators(self) -> None:
        self._validators = [
            ModelFormatValidator(),
            SchemaValidator(),
            PerformanceValidator(),
            BiasValidator(),
        ]

    def run_all(self, model_path: str, **kwargs: Any) -> list[ValidationResult]:
        results: list[ValidationResult] = []
        for validator in self._validators:
            try:
                result = validator.validate(model_path, **kwargs)
            except Exception as e:
                result = ValidationResult(
                    validator_name=validator.name,
                    passed=False,
                    score=0.0,
                    message=f"Validator error: {e}",
                )
            results.append(result)
            logger.info("Validation result", validator=validator.name, passed=result.passed, score=result.score)
        return results

    @staticmethod
    def all_passed(results: list[ValidationResult]) -> bool:
        return all(r.passed for r in results)

    @staticmethod
    def aggregate_score(results: list[ValidationResult]) -> float:
        if not results:
            return 0.0
        return sum(r.score for r in results) / len(results)
