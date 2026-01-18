"""Generate evaluation reports in HTML and JSON formats."""

import json
from typing import Any

from src.config.logging_config import get_logger

logger = get_logger(__name__)

HTML_TEMPLATE = """<!DOCTYPE html>
<html>
<head>
    <title>LLM Evaluation Report</title>
    <script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
    <style>
        body { font-family: Arial, sans-serif; margin: 40px; background: #f5f5f5; }
        .container { max-width: 1200px; margin: 0 auto; background: white; padding: 30px; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }
        h1 { color: #1a1a2e; }
        h2 { color: #16213e; border-bottom: 2px solid #e2e8f0; padding-bottom: 8px; }
        table { width: 100%; border-collapse: collapse; margin: 20px 0; }
        th, td { padding: 12px; text-align: left; border-bottom: 1px solid #e2e8f0; }
        th { background: #f8fafc; font-weight: 600; }
        .metric-card { display: inline-block; padding: 20px; margin: 10px; background: #f0f9ff; border-radius: 8px; min-width: 150px; text-align: center; }
        .metric-value { font-size: 2em; font-weight: bold; color: #0369a1; }
        .metric-name { color: #64748b; margin-top: 5px; }
        .chart { margin: 20px 0; }
    </style>
</head>
<body>
<div class="container">
    <h1>LLM Evaluation Report</h1>
    <p>Generated for evaluation run</p>

    <h2>Overall Metrics</h2>
    <div id="metrics-cards">{metrics_cards}</div>

    <h2>Per-Task Breakdown</h2>
    <table>
        <tr><th>Task</th>{metric_headers}</tr>
        {task_rows}
    </table>

    <h2>Score Distribution</h2>
    <div id="chart" class="chart"></div>
    <script>
        var data = {chart_data};
        Plotly.newPlot('chart', data.traces, data.layout);
    </script>

    <h2>Sample Predictions</h2>
    <table>
        <tr><th>Input</th><th>Prediction</th><th>Reference</th><th>Score</th></tr>
        {sample_rows}
    </table>
</div>
</body>
</html>"""


class ReportGenerator:
    """Generate evaluation reports in multiple formats."""

    def generate_html(
        self,
        overall_metrics: dict[str, float],
        per_task_metrics: dict[str, dict[str, float]] | None = None,
        samples: list[dict[str, Any]] | None = None,
    ) -> str:
        """Generate an HTML evaluation report."""
        # Metric cards
        cards = ""
        for name, value in overall_metrics.items():
            cards += f'<div class="metric-card"><div class="metric-value">{value:.3f}</div><div class="metric-name">{name}</div></div>'

        # Metric headers and task rows
        all_metrics = list(overall_metrics.keys())
        headers = "".join(f"<th>{m}</th>" for m in all_metrics)
        task_rows = ""
        if per_task_metrics:
            for task, metrics in per_task_metrics.items():
                cells = "".join(f"<td>{metrics.get(m, 0):.3f}</td>" for m in all_metrics)
                task_rows += f"<tr><td>{task}</td>{cells}</tr>"

        # Chart data
        chart_data = {
            "traces": [{
                "type": "bar",
                "x": list(overall_metrics.keys()),
                "y": list(overall_metrics.values()),
                "marker": {"color": "#0369a1"},
            }],
            "layout": {
                "title": "Metric Scores",
                "yaxis": {"range": [0, 1]},
                "margin": {"t": 40},
            },
        }

        # Sample rows
        sample_rows = ""
        if samples:
            for s in samples[:20]:
                scores = s.get("scores", {})
                score_str = ", ".join(f"{k}: {v:.3f}" for k, v in scores.items())
                sample_rows += f"<tr><td>{_escape(s.get('input', '')[:100])}</td><td>{_escape(s.get('prediction', '')[:100])}</td><td>{_escape(s.get('reference', '')[:100])}</td><td>{score_str}</td></tr>"

        html = HTML_TEMPLATE.format(
            metrics_cards=cards,
            metric_headers=headers,
            task_rows=task_rows,
            chart_data=json.dumps(chart_data),
            sample_rows=sample_rows,
        )
        return html

    def generate_json(
        self,
        overall_metrics: dict[str, float],
        per_task_metrics: dict[str, dict[str, float]] | None = None,
        samples: list[dict[str, Any]] | None = None,
    ) -> str:
        """Generate a JSON evaluation report."""
        report = {
            "overall_metrics": overall_metrics,
            "per_task_metrics": per_task_metrics or {},
            "num_samples": len(samples) if samples else 0,
            "samples": samples[:50] if samples else [],
        }
        return json.dumps(report, indent=2, default=str)


def _escape(text: str) -> str:
    """Escape HTML special characters."""
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
