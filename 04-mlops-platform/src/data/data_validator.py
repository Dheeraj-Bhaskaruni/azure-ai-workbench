"""
Data validation using patterns inspired by Great Expectations.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np

from src.config.logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class ExpectationResult:
    """Result of a single expectation check."""
    expectation_type: str
    column: str
    success: bool
    observed_value: Any = None
    expected: Any = None
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class ValidationReport:
    """Full validation report for a dataset."""
    dataset_name: str
    num_expectations: int = 0
    num_passed: int = 0
    num_failed: int = 0
    results: list[ExpectationResult] = field(default_factory=list)
    success: bool = True
    run_time_seconds: float = 0.0

    @property
    def pass_rate(self) -> float:
        return self.num_passed / self.num_expectations if self.num_expectations > 0 else 0.0

    @property
    def failures(self) -> list[ExpectationResult]:
        return [r for r in self.results if not r.success]


class Expectation:
    """Base expectation that can be applied to data."""

    def __init__(self, expectation_type: str, column: str, **kwargs: Any):
        self.expectation_type = expectation_type
        self.column = column
        self.kwargs = kwargs

    def evaluate(self, data: dict[str, np.ndarray]) -> ExpectationResult:
        """Evaluate this expectation against data."""
        if self.column not in data:
            return ExpectationResult(
                expectation_type=self.expectation_type,
                column=self.column,
                success=False,
                details={"error": f"Column {self.column} not found"},
            )

        col_data = data[self.column]
        evaluator = EXPECTATION_EVALUATORS.get(self.expectation_type)
        if evaluator is None:
            return ExpectationResult(
                expectation_type=self.expectation_type,
                column=self.column,
                success=False,
                details={"error": f"Unknown expectation type: {self.expectation_type}"},
            )

        return evaluator(self.column, col_data, **self.kwargs)


# Expectation evaluator functions
def _expect_not_null(column: str, data: np.ndarray, **kwargs: Any) -> ExpectationResult:
    null_count = int(np.sum(np.isnan(data.astype(float)))) if data.dtype.kind == "f" else 0
    max_null_pct = kwargs.get("max_null_pct", 0.0)
    null_pct = null_count / len(data) if len(data) > 0 else 0.0
    return ExpectationResult(
        expectation_type="expect_column_values_to_not_be_null",
        column=column,
        success=null_pct <= max_null_pct,
        observed_value=null_pct,
        expected=max_null_pct,
        details={"null_count": null_count, "total_count": len(data)},
    )


def _expect_between(column: str, data: np.ndarray, **kwargs: Any) -> ExpectationResult:
    min_val = kwargs.get("min_value", float("-inf"))
    max_val = kwargs.get("max_value", float("inf"))
    out_of_range = int(np.sum((data < min_val) | (data > max_val)))
    success = out_of_range == 0
    return ExpectationResult(
        expectation_type="expect_column_values_to_be_between",
        column=column,
        success=success,
        observed_value={"min": float(np.min(data)), "max": float(np.max(data))},
        expected={"min_value": min_val, "max_value": max_val},
        details={"out_of_range_count": out_of_range},
    )


def _expect_unique(column: str, data: np.ndarray, **kwargs: Any) -> ExpectationResult:
    unique_count = len(np.unique(data))
    total = len(data)
    success = unique_count == total
    return ExpectationResult(
        expectation_type="expect_column_values_to_be_unique",
        column=column,
        success=success,
        observed_value=unique_count,
        expected=total,
        details={"duplicate_count": total - unique_count},
    )


def _expect_in_set(column: str, data: np.ndarray, **kwargs: Any) -> ExpectationResult:
    value_set = set(kwargs.get("value_set", []))
    not_in_set = sum(1 for v in data if v not in value_set)
    success = not_in_set == 0
    return ExpectationResult(
        expectation_type="expect_column_values_to_be_in_set",
        column=column,
        success=success,
        observed_value=not_in_set,
        expected=value_set,
        details={"out_of_set_count": not_in_set},
    )


def _expect_mean_between(column: str, data: np.ndarray, **kwargs: Any) -> ExpectationResult:
    mean = float(np.mean(data))
    min_val = kwargs.get("min_value", float("-inf"))
    max_val = kwargs.get("max_value", float("inf"))
    success = min_val <= mean <= max_val
    return ExpectationResult(
        expectation_type="expect_column_mean_to_be_between",
        column=column,
        success=success,
        observed_value=mean,
        expected={"min_value": min_val, "max_value": max_val},
    )


def _expect_std_between(column: str, data: np.ndarray, **kwargs: Any) -> ExpectationResult:
    std = float(np.std(data))
    min_val = kwargs.get("min_value", 0.0)
    max_val = kwargs.get("max_value", float("inf"))
    success = min_val <= std <= max_val
    return ExpectationResult(
        expectation_type="expect_column_stdev_to_be_between",
        column=column,
        success=success,
        observed_value=std,
        expected={"min_value": min_val, "max_value": max_val},
    )


def _expect_row_count(column: str, data: np.ndarray, **kwargs: Any) -> ExpectationResult:
    count = len(data)
    min_count = kwargs.get("min_value", 0)
    max_count = kwargs.get("max_value", float("inf"))
    success = min_count <= count <= max_count
    return ExpectationResult(
        expectation_type="expect_table_row_count_to_be_between",
        column=column,
        success=success,
        observed_value=count,
        expected={"min_value": min_count, "max_value": max_count},
    )


EXPECTATION_EVALUATORS: dict[str, Callable[..., ExpectationResult]] = {
    "expect_column_values_to_not_be_null": _expect_not_null,
    "expect_column_values_to_be_between": _expect_between,
    "expect_column_values_to_be_unique": _expect_unique,
    "expect_column_values_to_be_in_set": _expect_in_set,
    "expect_column_mean_to_be_between": _expect_mean_between,
    "expect_column_stdev_to_be_between": _expect_std_between,
    "expect_table_row_count_to_be_between": _expect_row_count,
}


class DataValidator:
    """
    Data validator using expectation-based validation.
    """

    def __init__(self, dataset_name: str = ""):
        self._dataset_name = dataset_name
        self._expectations: list[Expectation] = []

    def expect_column_values_to_not_be_null(self, column: str, max_null_pct: float = 0.0) -> DataValidator:
        self._expectations.append(Expectation("expect_column_values_to_not_be_null", column, max_null_pct=max_null_pct))
        return self

    def expect_column_values_to_be_between(self, column: str, min_value: float, max_value: float) -> DataValidator:
        self._expectations.append(Expectation("expect_column_values_to_be_between", column, min_value=min_value, max_value=max_value))
        return self

    def expect_column_values_to_be_unique(self, column: str) -> DataValidator:
        self._expectations.append(Expectation("expect_column_values_to_be_unique", column))
        return self

    def expect_column_values_to_be_in_set(self, column: str, value_set: list[Any]) -> DataValidator:
        self._expectations.append(Expectation("expect_column_values_to_be_in_set", column, value_set=value_set))
        return self

    def expect_column_mean_to_be_between(self, column: str, min_value: float, max_value: float) -> DataValidator:
        self._expectations.append(Expectation("expect_column_mean_to_be_between", column, min_value=min_value, max_value=max_value))
        return self

    def expect_column_stdev_to_be_between(self, column: str, min_value: float, max_value: float) -> DataValidator:
        self._expectations.append(Expectation("expect_column_stdev_to_be_between", column, min_value=min_value, max_value=max_value))
        return self

    def expect_table_row_count_to_be_between(self, column: str, min_value: int, max_value: int) -> DataValidator:
        self._expectations.append(Expectation("expect_table_row_count_to_be_between", column, min_value=min_value, max_value=max_value))
        return self

    def validate(self, data: dict[str, np.ndarray]) -> ValidationReport:
        """Run all expectations against the data."""
        import time as _time
        start = _time.time()

        results: list[ExpectationResult] = []
        for exp in self._expectations:
            result = exp.evaluate(data)
            results.append(result)

        elapsed = _time.time() - start
        passed = sum(1 for r in results if r.success)
        failed = len(results) - passed

        report = ValidationReport(
            dataset_name=self._dataset_name,
            num_expectations=len(results),
            num_passed=passed,
            num_failed=failed,
            results=results,
            success=failed == 0,
            run_time_seconds=elapsed,
        )

        if report.success:
            logger.info("Data validation passed", dataset=self._dataset_name, expectations=len(results))
        else:
            logger.warning("Data validation failed", dataset=self._dataset_name, failures=failed)

        return report
