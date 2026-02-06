"""Generate Grafana dashboard JSON for model serving metrics."""

from __future__ import annotations

import json
from typing import Any


def generate_model_serving_dashboard(
    title: str = "Model Serving Dashboard",
    datasource: str = "Prometheus",
    refresh_interval: str = "10s",
) -> dict[str, Any]:
    """Generate a comprehensive Grafana dashboard JSON for model serving.

    Args:
        title: Dashboard title.
        datasource: Prometheus datasource name.
        refresh_interval: Auto-refresh interval.

    Returns:
        Dict representing a complete Grafana dashboard.
    """
    uid = "model-serving-main"

    panels = [
        _panel_request_rate(datasource, grid_pos=(0, 0, 12, 8)),
        _panel_latency_percentiles(datasource, grid_pos=(12, 0, 12, 8)),
        _panel_tokens_per_second(datasource, grid_pos=(0, 8, 12, 8)),
        _panel_error_rate(datasource, grid_pos=(12, 8, 12, 8)),
        _panel_gpu_utilization(datasource, grid_pos=(0, 16, 8, 8)),
        _panel_gpu_memory(datasource, grid_pos=(8, 16, 8, 8)),
        _panel_gpu_temperature(datasource, grid_pos=(16, 16, 8, 8)),
        _panel_batch_size(datasource, grid_pos=(0, 24, 12, 8)),
        _panel_queue_depth(datasource, grid_pos=(12, 24, 12, 8)),
        _panel_active_connections(datasource, grid_pos=(0, 32, 12, 8)),
        _panel_replica_count(datasource, grid_pos=(12, 32, 12, 8)),
        _panel_model_info(datasource, grid_pos=(0, 40, 24, 4)),
    ]

    dashboard: dict[str, Any] = {
        "uid": uid,
        "title": title,
        "tags": ["model-serving", "llm", "inference"],
        "timezone": "browser",
        "refresh": refresh_interval,
        "schemaVersion": 39,
        "version": 1,
        "editable": True,
        "time": {"from": "now-1h", "to": "now"},
        "templating": {
            "list": [
                {
                    "name": "instance",
                    "type": "query",
                    "datasource": datasource,
                    "query": 'label_values(model_serving_requests_total, instance)',
                    "refresh": 2,
                    "multi": True,
                    "includeAll": True,
                }
            ]
        },
        "panels": panels,
    }

    return dashboard


def save_dashboard(dashboard: dict[str, Any], output_path: str) -> None:
    """Save a dashboard to a JSON file.

    Args:
        dashboard: Dashboard dict.
        output_path: Output file path.
    """
    with open(output_path, "w") as f:
        json.dump(dashboard, f, indent=2)


def _make_panel(
    title: str,
    panel_type: str,
    targets: list[dict[str, Any]],
    grid_pos: tuple[int, int, int, int],
    datasource: str,
    unit: str = "",
    **extra: Any,
) -> dict[str, Any]:
    """Create a Grafana panel definition."""
    x, y, w, h = grid_pos
    panel: dict[str, Any] = {
        "title": title,
        "type": panel_type,
        "datasource": datasource,
        "targets": targets,
        "gridPos": {"x": x, "y": y, "w": w, "h": h},
        "fieldConfig": {
            "defaults": {"unit": unit},
            "overrides": [],
        },
        "options": {},
    }
    panel.update(extra)
    return panel


def _target(expr: str, legend: str = "", datasource: str = "Prometheus") -> dict[str, Any]:
    """Create a Prometheus query target."""
    return {
        "expr": expr,
        "legendFormat": legend,
        "datasource": datasource,
        "refId": "A",
    }


def _panel_request_rate(ds: str, grid_pos: tuple[int, int, int, int]) -> dict[str, Any]:
    return _make_panel(
        title="Request Rate",
        panel_type="timeseries",
        targets=[
            _target('rate(model_serving_requests_total[5m])', "{{endpoint}} - {{status}}", ds),
        ],
        grid_pos=grid_pos,
        datasource=ds,
        unit="reqps",
    )


def _panel_latency_percentiles(ds: str, grid_pos: tuple[int, int, int, int]) -> dict[str, Any]:
    return _make_panel(
        title="Request Latency Percentiles",
        panel_type="timeseries",
        targets=[
            _target('histogram_quantile(0.50, rate(model_serving_request_duration_seconds_bucket[5m]))', "p50", ds),
            _target('histogram_quantile(0.95, rate(model_serving_request_duration_seconds_bucket[5m]))', "p95", ds),
            _target('histogram_quantile(0.99, rate(model_serving_request_duration_seconds_bucket[5m]))', "p99", ds),
        ],
        grid_pos=grid_pos,
        datasource=ds,
        unit="s",
    )


def _panel_tokens_per_second(ds: str, grid_pos: tuple[int, int, int, int]) -> dict[str, Any]:
    return _make_panel(
        title="Tokens Generated / Second",
        panel_type="timeseries",
        targets=[
            _target('rate(model_serving_tokens_generated_total[5m])', "tokens/s", ds),
        ],
        grid_pos=grid_pos,
        datasource=ds,
        unit="short",
    )


def _panel_error_rate(ds: str, grid_pos: tuple[int, int, int, int]) -> dict[str, Any]:
    return _make_panel(
        title="Error Rate",
        panel_type="timeseries",
        targets=[
            _target(
                'rate(model_serving_errors_total[5m]) / rate(model_serving_requests_total[5m])',
                "{{error_type}}",
                ds,
            ),
        ],
        grid_pos=grid_pos,
        datasource=ds,
        unit="percentunit",
    )


def _panel_gpu_utilization(ds: str, grid_pos: tuple[int, int, int, int]) -> dict[str, Any]:
    return _make_panel(
        title="GPU Utilization",
        panel_type="gauge",
        targets=[
            _target('model_serving_gpu_utilization_percent', "GPU {{device}}", ds),
        ],
        grid_pos=grid_pos,
        datasource=ds,
        unit="percent",
    )


def _panel_gpu_memory(ds: str, grid_pos: tuple[int, int, int, int]) -> dict[str, Any]:
    return _make_panel(
        title="GPU Memory Usage",
        panel_type="timeseries",
        targets=[
            _target('model_serving_gpu_memory_used_bytes', "Used GPU {{device}}", ds),
            _target('model_serving_gpu_memory_total_bytes', "Total GPU {{device}}", ds),
        ],
        grid_pos=grid_pos,
        datasource=ds,
        unit="bytes",
    )


def _panel_gpu_temperature(ds: str, grid_pos: tuple[int, int, int, int]) -> dict[str, Any]:
    return _make_panel(
        title="GPU Temperature",
        panel_type="gauge",
        targets=[
            _target('model_serving_gpu_temperature_celsius', "GPU {{device}}", ds),
        ],
        grid_pos=grid_pos,
        datasource=ds,
        unit="celsius",
    )


def _panel_batch_size(ds: str, grid_pos: tuple[int, int, int, int]) -> dict[str, Any]:
    return _make_panel(
        title="Batch Size Distribution",
        panel_type="histogram",
        targets=[
            _target('model_serving_batch_size_bucket', "batch", ds),
        ],
        grid_pos=grid_pos,
        datasource=ds,
    )


def _panel_queue_depth(ds: str, grid_pos: tuple[int, int, int, int]) -> dict[str, Any]:
    return _make_panel(
        title="Batch Queue Depth",
        panel_type="timeseries",
        targets=[
            _target('model_serving_batch_queue_depth', "queue depth", ds),
        ],
        grid_pos=grid_pos,
        datasource=ds,
    )


def _panel_active_connections(ds: str, grid_pos: tuple[int, int, int, int]) -> dict[str, Any]:
    return _make_panel(
        title="Active Connections",
        panel_type="timeseries",
        targets=[
            _target('model_serving_active_connections', "connections", ds),
        ],
        grid_pos=grid_pos,
        datasource=ds,
    )


def _panel_replica_count(ds: str, grid_pos: tuple[int, int, int, int]) -> dict[str, Any]:
    return _make_panel(
        title="Replica Count",
        panel_type="stat",
        targets=[
            _target('model_serving_replica_count', "replicas", ds),
        ],
        grid_pos=grid_pos,
        datasource=ds,
    )


def _panel_model_info(ds: str, grid_pos: tuple[int, int, int, int]) -> dict[str, Any]:
    return _make_panel(
        title="Model Information",
        panel_type="table",
        targets=[
            _target('model_serving_model_info', "", ds),
        ],
        grid_pos=grid_pos,
        datasource=ds,
    )
