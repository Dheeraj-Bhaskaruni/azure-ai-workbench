"""
Aggregate data for monitoring dashboards.
"""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timedelta
from typing import Any, Optional

from pydantic import BaseModel, Field

from src.monitoring.collector import MetricAggregation, MetricsCollector
from src.monitoring.alerter import AlertManager
from src.config.logging_config import get_logger

logger = get_logger(__name__)


class TimeSeriesPoint(BaseModel):
    timestamp: datetime
    value: float


class DashboardMetrics(BaseModel):
    """Metrics for a single model dashboard view."""
    model_name: str
    model_version: str = ""
    request_count_24h: int = 0
    error_rate_24h: float = 0.0
    latency_p50_24h: float = 0.0
    latency_p99_24h: float = 0.0
    throughput_rps: float = 0.0
    active_alerts: int = 0
    drift_status: str = "unknown"
    quality_score: Optional[float] = None


class TimeSeriesData(BaseModel):
    """Time series data for chart rendering."""
    metric_name: str
    model_name: str
    points: list[TimeSeriesPoint] = Field(default_factory=list)
    resolution: str = "1m"  # 1m, 5m, 1h, 1d


class DashboardDataAggregator:
    """
    Aggregates data from various monitoring components
    for dashboard consumption.
    """

    def __init__(
        self,
        collector: MetricsCollector | None = None,
        alert_manager: AlertManager | None = None,
    ):
        self._collector = collector
        self._alert_manager = alert_manager

    def get_model_overview(self, model_name: str, model_version: str | None = None) -> DashboardMetrics:
        """Get overview metrics for a model."""
        metrics = DashboardMetrics(model_name=model_name, model_version=model_version or "")

        if self._collector:
            # 24-hour aggregation
            agg = self._collector.aggregate(model_name, model_version, window_seconds=86400)
            metrics.request_count_24h = agg.request_count
            metrics.error_rate_24h = agg.error_rate
            metrics.latency_p50_24h = agg.latency_p50_ms
            metrics.latency_p99_24h = agg.latency_p99_ms
            metrics.throughput_rps = self._collector.get_throughput(model_name)

        if self._alert_manager:
            active = self._alert_manager.get_active_alerts(model_name=model_name)
            metrics.active_alerts = len(active)

        return metrics

    def get_latency_timeseries(
        self,
        model_name: str,
        window_hours: int = 24,
        resolution_minutes: int = 5,
    ) -> TimeSeriesData:
        """Generate latency time series for charting."""
        ts = TimeSeriesData(metric_name="latency_p50_ms", model_name=model_name, resolution=f"{resolution_minutes}m")

        if not self._collector:
            return ts

        history = self._collector.get_aggregation_history(model_name, limit=window_hours * 60 // resolution_minutes)
        for agg in history:
            ts.points.append(TimeSeriesPoint(timestamp=agg.window_end, value=agg.latency_p50_ms))

        return ts

    def get_error_rate_timeseries(
        self,
        model_name: str,
        window_hours: int = 24,
    ) -> TimeSeriesData:
        """Generate error rate time series."""
        ts = TimeSeriesData(metric_name="error_rate", model_name=model_name)

        if not self._collector:
            return ts

        history = self._collector.get_aggregation_history(model_name)
        for agg in history:
            ts.points.append(TimeSeriesPoint(timestamp=agg.window_end, value=agg.error_rate))

        return ts

    def get_throughput_timeseries(
        self,
        model_name: str,
        window_hours: int = 24,
    ) -> TimeSeriesData:
        """Generate throughput time series."""
        ts = TimeSeriesData(metric_name="throughput_rps", model_name=model_name)

        if not self._collector:
            return ts

        history = self._collector.get_aggregation_history(model_name)
        for agg in history:
            ts.points.append(TimeSeriesPoint(timestamp=agg.window_end, value=agg.predictions_per_second))

        return ts

    def get_multi_model_comparison(self, model_names: list[str]) -> list[DashboardMetrics]:
        """Get overview metrics for multiple models side by side."""
        return [self.get_model_overview(name) for name in model_names]

    def get_alert_timeline(
        self,
        model_name: str | None = None,
        window_hours: int = 72,
    ) -> list[dict[str, Any]]:
        """Get alert events for timeline visualization."""
        if not self._alert_manager:
            return []

        alerts = self._alert_manager.get_alert_history(model_name=model_name, limit=200)
        since = datetime.utcnow() - timedelta(hours=window_hours)

        return [
            {
                "id": a.id,
                "title": a.title,
                "severity": a.severity.value,
                "status": a.status.value,
                "model_name": a.model_name,
                "first_seen": a.first_seen.isoformat(),
                "last_seen": a.last_seen.isoformat(),
                "count": a.count,
            }
            for a in alerts
            if a.first_seen >= since
        ]

    def get_model_health_summary(self, model_names: list[str]) -> dict[str, str]:
        """
        Get health status for each model: healthy, degraded, critical.
        """
        summary: dict[str, str] = {}
        for name in model_names:
            overview = self.get_model_overview(name)
            if overview.active_alerts > 0 and overview.error_rate_24h > 0.1:
                summary[name] = "critical"
            elif overview.error_rate_24h > 0.05 or overview.active_alerts > 0:
                summary[name] = "degraded"
            else:
                summary[name] = "healthy"
        return summary
