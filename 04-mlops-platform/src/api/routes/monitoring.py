"""
Monitoring API endpoints.
"""
from __future__ import annotations

from fastapi import APIRouter, HTTPException

from src.api.schemas import AlertResponse, MetricsResponse, PredictionLog
from src.monitoring.alerter import AlertManager
from src.monitoring.collector import MetricsCollector

router = APIRouter()

_collector = MetricsCollector()
_alert_manager = AlertManager()


@router.post("/predictions")
async def log_prediction(data: PredictionLog) -> dict[str, str]:
    """Log a prediction for monitoring."""
    _collector.record_prediction(
        model_name=data.model_name,
        model_version=data.model_version,
        input_data=data.input_data,
        output=data.output,
        latency_ms=data.latency_ms,
        error=data.error,
    )
    return {"status": "recorded"}


@router.get("/metrics/{model_name}", response_model=MetricsResponse)
async def get_metrics(model_name: str, window_seconds: int = 3600) -> MetricsResponse:
    """Get aggregated metrics for a model."""
    agg = _collector.aggregate(model_name, window_seconds=window_seconds)
    return MetricsResponse(
        model_name=agg.model_name,
        model_version=agg.model_version,
        request_count=agg.request_count,
        error_rate=agg.error_rate,
        latency_p50_ms=agg.latency_p50_ms,
        latency_p95_ms=agg.latency_p95_ms,
        latency_p99_ms=agg.latency_p99_ms,
        throughput_rps=agg.predictions_per_second,
    )


@router.get("/alerts", response_model=list[AlertResponse])
async def get_alerts(model_name: str | None = None) -> list[AlertResponse]:
    """Get active alerts."""
    alerts = _alert_manager.get_active_alerts(model_name=model_name)
    return [
        AlertResponse(
            id=a.id, title=a.title, severity=a.severity.value,
            status=a.status.value, model_name=a.model_name,
            count=a.count, first_seen=a.first_seen, last_seen=a.last_seen,
        )
        for a in alerts
    ]


@router.post("/alerts/{alert_id}/acknowledge")
async def acknowledge_alert(alert_id: str, by: str = "api") -> dict[str, str]:
    """Acknowledge an alert."""
    alert = _alert_manager.acknowledge(alert_id, by=by)
    if not alert:
        raise HTTPException(status_code=404, detail="Alert not found")
    return {"status": alert.status.value}


@router.post("/alerts/{alert_id}/resolve")
async def resolve_alert(alert_id: str) -> dict[str, str]:
    """Resolve an alert."""
    alert = _alert_manager.resolve(alert_id)
    if not alert:
        raise HTTPException(status_code=404, detail="Alert not found")
    return {"status": alert.status.value}


@router.get("/alerts/summary")
async def alert_summary() -> dict:
    """Get alert summary statistics."""
    return _alert_manager.get_summary()


@router.get("/errors/{model_name}")
async def error_breakdown(model_name: str, window_seconds: int = 3600) -> dict[str, int]:
    """Get error breakdown for a model."""
    return _collector.get_error_breakdown(model_name, window_seconds=window_seconds)


@router.get("/throughput/{model_name}")
async def get_throughput(model_name: str, window_seconds: int = 60) -> dict[str, float]:
    """Get current throughput for a model."""
    rps = _collector.get_throughput(model_name, window_seconds=window_seconds)
    return {"model_name": model_name, "requests_per_second": rps}
