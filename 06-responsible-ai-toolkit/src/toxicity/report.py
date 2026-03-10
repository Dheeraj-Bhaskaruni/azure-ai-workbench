"""Toxicity HTML report generation with Plotly charts."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import plotly.graph_objects as go

from src.toxicity.batch_scanner import ScanReport


def _score_distribution_chart(results: list[dict[str, Any]]) -> str:
    """Create a histogram of toxicity scores."""
    scores = [r["score"] for r in results]
    fig = go.Figure(
        data=[go.Histogram(x=scores, nbinsx=50, marker_color="#EF553B")]
    )
    fig.update_layout(
        title="Toxicity Score Distribution",
        xaxis_title="Score",
        yaxis_title="Count",
        template="plotly_white",
        height=400,
    )
    return fig.to_html(full_html=False, include_plotlyjs=False)


def _label_pie_chart(label_distribution: dict[str, int]) -> str:
    """Create a pie chart of label distribution."""
    labels = list(label_distribution.keys())
    values = list(label_distribution.values())
    fig = go.Figure(data=[go.Pie(labels=labels, values=values, hole=0.4)])
    fig.update_layout(
        title="Label Distribution",
        template="plotly_white",
        height=400,
    )
    return fig.to_html(full_html=False, include_plotlyjs=False)


def _top_toxic_bar_chart(top_toxic: list[dict[str, Any]], n: int = 15) -> str:
    """Create a bar chart of the most toxic items."""
    items = top_toxic[:n]
    texts = [r["text"][:60] + "..." if len(r["text"]) > 60 else r["text"] for r in items]
    scores = [r["score"] for r in items]
    fig = go.Figure(
        data=[go.Bar(x=scores, y=texts, orientation="h", marker_color="#EF553B")]
    )
    fig.update_layout(
        title=f"Top {n} Most Toxic Items",
        xaxis_title="Toxicity Score",
        template="plotly_white",
        height=max(400, len(items) * 30),
        yaxis=dict(autorange="reversed"),
    )
    return fig.to_html(full_html=False, include_plotlyjs=False)


def _gauge_chart(value: float, title: str) -> str:
    """Create a gauge chart for a single metric."""
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=value * 100,
            title={"text": title},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#EF553B"},
                "steps": [
                    {"range": [0, 25], "color": "#2ECC71"},
                    {"range": [25, 50], "color": "#F1C40F"},
                    {"range": [50, 75], "color": "#E67E22"},
                    {"range": [75, 100], "color": "#E74C3C"},
                ],
            },
        )
    )
    fig.update_layout(height=300, template="plotly_white")
    return fig.to_html(full_html=False, include_plotlyjs=False)


def generate_toxicity_report(
    report: ScanReport,
    title: str = "Toxicity Scan Report",
    output_path: str | Path | None = None,
) -> str:
    """Generate a comprehensive HTML toxicity report.

    Args:
        report: ScanReport from a batch scan.
        title: Report title.
        output_path: Optional file path to save the HTML report.

    Returns:
        HTML string of the report.
    """
    summary = report.summary()
    top_toxic = report.top_toxic(15)
    results_dicts = [r.to_dict() for r in report.results]

    score_dist_html = _score_distribution_chart(results_dicts)
    label_pie_html = _label_pie_chart(summary["label_distribution"])
    top_toxic_html = _top_toxic_bar_chart(top_toxic)
    gauge_html = _gauge_chart(summary["toxic_ratio"], "Toxic Content Ratio")

    timestamp = datetime.now(timezone.utc).isoformat()

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{title}</title>
    <script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
    <style>
        * {{ margin: 0; padding: 0; box-sizing: border-box; }}
        body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
               background: #f5f6fa; color: #2c3e50; line-height: 1.6; }}
        .container {{ max-width: 1200px; margin: 0 auto; padding: 2rem; }}
        header {{ background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                 color: white; padding: 2rem; border-radius: 12px; margin-bottom: 2rem; }}
        header h1 {{ font-size: 2rem; margin-bottom: 0.5rem; }}
        .meta {{ opacity: 0.8; font-size: 0.9rem; }}
        .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
                gap: 1.5rem; margin-bottom: 2rem; }}
        .card {{ background: white; border-radius: 12px; padding: 1.5rem;
                box-shadow: 0 2px 10px rgba(0,0,0,0.08); }}
        .card h3 {{ font-size: 0.85rem; text-transform: uppercase; color: #7f8c8d;
                   margin-bottom: 0.5rem; }}
        .card .value {{ font-size: 2rem; font-weight: 700; }}
        .card .value.danger {{ color: #e74c3c; }}
        .card .value.success {{ color: #2ecc71; }}
        .chart-container {{ background: white; border-radius: 12px; padding: 1.5rem;
                          box-shadow: 0 2px 10px rgba(0,0,0,0.08); margin-bottom: 2rem; }}
        table {{ width: 100%; border-collapse: collapse; }}
        th, td {{ padding: 0.75rem 1rem; text-align: left; border-bottom: 1px solid #ecf0f1; }}
        th {{ background: #f8f9fa; font-weight: 600; }}
        .badge {{ padding: 0.25rem 0.75rem; border-radius: 20px; font-size: 0.8rem; font-weight: 600; }}
        .badge.toxic {{ background: #fde8e8; color: #e74c3c; }}
        .badge.safe {{ background: #e8fdf0; color: #2ecc71; }}
        footer {{ text-align: center; padding: 2rem; color: #95a5a6; font-size: 0.85rem; }}
    </style>
</head>
<body>
    <div class="container">
        <header>
            <h1>{title}</h1>
            <div class="meta">Generated: {timestamp} | Items scanned: {summary['total_scanned']}
            | Duration: {summary['scan_duration_seconds']}s</div>
        </header>

        <div class="grid">
            <div class="card">
                <h3>Total Scanned</h3>
                <div class="value">{summary['total_scanned']}</div>
            </div>
            <div class="card">
                <h3>Toxic Items</h3>
                <div class="value danger">{summary['toxic_count']}</div>
            </div>
            <div class="card">
                <h3>Toxic Ratio</h3>
                <div class="value {'danger' if summary['toxic_ratio'] > 0.1 else 'success'}">{summary['toxic_ratio']:.1%}</div>
            </div>
            <div class="card">
                <h3>Average Score</h3>
                <div class="value">{summary['average_score']:.4f}</div>
            </div>
        </div>

        <div class="chart-container">{gauge_html}</div>
        <div class="chart-container">{score_dist_html}</div>

        <div class="grid" style="grid-template-columns: 1fr 1fr;">
            <div class="chart-container">{label_pie_html}</div>
            <div class="chart-container">{top_toxic_html}</div>
        </div>

        <div class="chart-container">
            <h2 style="margin-bottom:1rem;">Top Toxic Items</h2>
            <table>
                <thead><tr><th>Text</th><th>Score</th><th>Label</th><th>Status</th></tr></thead>
                <tbody>
                    {''.join(
                        f'<tr><td>{r["text"][:100]}</td><td>{r["score"]:.4f}</td>'
                        f'<td>{r["label"]}</td>'
                        f'<td><span class="badge {"toxic" if r["is_toxic"] else "safe"}">'
                        f'{"Toxic" if r["is_toxic"] else "Safe"}</span></td></tr>'
                        for r in top_toxic
                    )}
                </tbody>
            </table>
        </div>

        <footer>
            <p>Responsible AI Toolkit - Toxicity Report</p>
            <p>Summary: {json.dumps(summary)}</p>
        </footer>
    </div>
</body>
</html>"""

    if output_path:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(html, encoding="utf-8")

    return html
