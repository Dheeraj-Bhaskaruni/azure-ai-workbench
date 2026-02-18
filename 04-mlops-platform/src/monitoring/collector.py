"""
Production metrics collector for model monitoring.
"""
from __future__ import annotations

import time
import uuid
from collections import defaultdict
from datetime import datetime, timedelta
from typing import Any, Optional

from pydantic import BaseModel, Field

from src.config.logging_config import get_logger

logger = get_logger(__name__)


class PredictionRecord(BaseModel):
    """A single prediction record for monitoring."""
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    model_name: str
    model_version: str
    input_data: dict[str, Any] = Field(default_factory=dict)
    output: Any = None
    ground_truth: Optional[Any] = None
    latency_ms: float = 0.0
    error: Optional[str] = None
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def is_error(self) -> bool:
        return self.error is not None


class MetricAggregation(BaseModel):
    """Aggregated metrics over a time window."""
    model_name: str
    model_version: str
    window_start: datetime
    window_end: datetime
    request_count: int = 0
    error_count: int = 0
    latency_p50_ms: float = 0.0
    latency_p95_ms: float = 0.0
    latency_p99_ms: float = 0.0
    latency_mean_ms: float = 0.0
    error_rate: float = 0.0
    predictions_per_second: float = 0.0
    custom_metrics: dict[str, float] = Field(default_factory=dict)


class MetricsCollector:
    """
    Collects and aggregates production metrics from model predictions.
    Provides sliding-window aggregation and percentile computation.
    """

    def __init__(self, max_records: int = 100_000, aggregation_interval_seconds: int = 60):
        self._records: list[PredictionRecord] = []
        self._max_records = max_records
        self._aggregation_interval = aggregation_interval_seconds
        self._aggregations: list[MetricAggregation] = []
        self._custom_metrics: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
        logger.info("Metrics collector initialized", max_records=max_records)

    def record_prediction(
        self,
        model_name: str,
        model_version: str,
        input_data: dict[str, Any],
        output: Any,
        latency_ms: float,
        error: str | None = None,
        ground_truth: Any = None,
        **metadata: Any,
    ) -> PredictionRecord:
        """Record a single prediction for monitoring."""
        record = PredictionRecord(
            model_name=model_name,
            model_version=model_version,
            input_data=input_data,
            output=output,
            latency_ms=latency_ms,
            error=error,
            ground_truth=ground_truth,
            metadata=metadata,
        )
        self._records.append(record)

        # Evict old records
        if len(self._records) > self._max_records:
            self._records = self._records[-self._max_records:]

        return record

    def record_custom_metric(self, model_name: str, metric_name: str, value: float) -> None:
        """Record a custom metric value."""
        self._custom_metrics[model_name][metric_name].append(value)
        # Keep bounded
        if len(self._custom_metrics[model_name][metric_name]) > self._max_records:
            self._custom_metrics[model_name][metric_name] = self._custom_metrics[model_name][metric_name][-self._max_records:]

    def get_records(
        self,
        model_name: str,
        model_version: str | None = None,
        since: datetime | None = None,
        limit: int = 1000,
    ) -> list[PredictionRecord]:
        """Retrieve prediction records with optional filtering."""
        results = [r for r in self._records if r.model_name == model_name]
        if model_version:
            results = [r for r in results if r.model_version == model_version]
        if since:
            results = [r for r in results if r.timestamp >= since]
        return results[-limit:]

    def aggregate(
        self,
        model_name: str,
        model_version: str | None = None,
        window_seconds: int | None = None,
    ) -> MetricAggregation:
        """Compute aggregated metrics over a time window."""
        window = window_seconds or self._aggregation_interval
        now = datetime.utcnow()
        start = now - timedelta(seconds=window)

        records = [
            r for r in self._records
            if r.model_name == model_name
            and r.timestamp >= start
            and (model_version is None or r.model_version == model_version)
        ]

        if not records:
            return MetricAggregation(
                model_name=model_name,
                model_version=model_version or "unknown",
                window_start=start,
                window_end=now,
            )

        version = model_version or records[0].model_version
        latencies = sorted([r.latency_ms for r in records])
        errors = sum(1 for r in records if r.is_error)
        total = len(records)

        agg = MetricAggregation(
            model_name=model_name,
            model_version=version,
            window_start=start,
            window_end=now,
            request_count=total,
            error_count=errors,
            latency_p50_ms=self._percentile(latencies, 50),
            latency_p95_ms=self._percentile(latencies, 95),
            latency_p99_ms=self._percentile(latencies, 99),
            latency_mean_ms=sum(latencies) / len(latencies),
            error_rate=errors / total if total > 0 else 0.0,
            predictions_per_second=total / window if window > 0 else 0.0,
        )

        self._aggregations.append(agg)
        return agg

    def get_aggregation_history(
        self,
        model_name: str,
        limit: int = 100,
    ) -> list[MetricAggregation]:
        """Get historical aggregations for a model."""
        results = [a for a in self._aggregations if a.model_name == model_name]
        return results[-limit:]

    def get_error_breakdown(self, model_name: str, window_seconds: int = 3600) -> dict[str, int]:
        """Break down errors by error message."""
        since = datetime.utcnow() - timedelta(seconds=window_seconds)
        errors: dict[str, int] = defaultdict(int)
        for r in self._records:
            if r.model_name == model_name and r.timestamp >= since and r.error:
                errors[r.error] += 1
        return dict(sorted(errors.items(), key=lambda x: x[1], reverse=True))

    def get_throughput(self, model_name: str, window_seconds: int = 60) -> float:
        """Get current throughput (requests/second)."""
        since = datetime.utcnow() - timedelta(seconds=window_seconds)
        count = sum(1 for r in self._records if r.model_name == model_name and r.timestamp >= since)
        return count / window_seconds if window_seconds > 0 else 0.0

    @staticmethod
    def _percentile(sorted_values: list[float], p: float) -> float:
        if not sorted_values:
            return 0.0
        k = (len(sorted_values) - 1) * (p / 100.0)
        f = int(k)
        c = f + 1
        if c >= len(sorted_values):
            return sorted_values[-1]
        d = k - f
        return sorted_values[f] + d * (sorted_values[c] - sorted_values[f])

    def clear(self, model_name: str | None = None) -> None:
        """Clear collected records, optionally for a specific model."""
        if model_name:
            self._records = [r for r in self._records if r.model_name != model_name]
        else:
            self._records.clear()
