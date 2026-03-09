"""Combined explanation HTML report with multiple visualization types."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import plotly.graph_objects as go

from src.explainability.token_attribution import AttributionResult


def _attribution_bar_chart(result: AttributionResult, title: str = "") -> str:
    """Create a horizontal bar chart of token attributions."""
    tokens = result.tokens
    attrs = result.attributions
    colors = ["#EF553B" if a > 0 else "#636EFA" for a in attrs]

    fig = go.Figure(
        data=[go.Bar(x=attrs, y=tokens, orientation="h", marker_color=colors)]
    )
    fig.update_layout(
        title=title or f"Token Attribution ({result.method})",
        xaxis_title="Attribution Score",
        template="plotly_white",
        height=max(400, len(tokens) * 22),
        yaxis=dict(autorange="reversed"),
    )
    return fig.to_html(full_html=False, include_plotlyjs=False)


def _feature_importance_chart(features: list[str], importances: list[float], method: str) -> str:
    """Create a bar chart of feature importances."""
    # Sort by absolute importance
    pairs = sorted(zip(features, importances), key=lambda x: abs(x[1]), reverse=True)[:15]
    f_sorted, i_sorted = zip(*pairs) if pairs else ([], [])
    colors = ["#EF553B" if v > 0 else "#636EFA" for v in i_sorted]

    fig = go.Figure(
        data=[go.Bar(x=list(i_sorted), y=list(f_sorted), orientation="h", marker_color=colors)]
    )
    fig.update_layout(
        title=f"Feature Importance ({method})",
        xaxis_title="Importance",
        template="plotly_white",
        height=max(350, len(f_sorted) * 28),
        yaxis=dict(autorange="reversed"),
    )
    return fig.to_html(full_html=False, include_plotlyjs=False)


def _confidence_gauge(confidence: float, title: str = "Explanation Confidence") -> str:
    """Gauge chart for explanation confidence."""
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=confidence * 100,
            title={"text": title},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#636EFA"},
                "steps": [
                    {"range": [0, 40], "color": "#E74C3C"},
                    {"range": [40, 70], "color": "#F1C40F"},
                    {"range": [70, 100], "color": "#2ECC71"},
                ],
            },
        )
    )
    fig.update_layout(height=280, template="plotly_white")
    return fig.to_html(full_html=False, include_plotlyjs=False)


def _highlighted_text(tokens: list[str], scores: list[float]) -> str:
    """Generate HTML with tokens highlighted by attribution score."""
    max_abs = max(abs(s) for s in scores) if scores else 1.0
    if max_abs == 0:
        max_abs = 1.0

    parts: list[str] = []
    for token, score in zip(tokens, scores):
        normalized = score / max_abs
        if normalized > 0:
            r, g, b = 255, int(255 * (1 - normalized)), int(255 * (1 - normalized))
        elif normalized < 0:
            r, g, b = int(255 * (1 + normalized)), int(255 * (1 + normalized)), 255
        else:
            r, g, b = 255, 255, 255
        parts.append(
            f'<span style="background-color: rgba({r},{g},{b},0.6); '
            f'padding: 2px 4px; margin: 1px; border-radius: 3px; '
            f'display: inline-block;" title="Score: {score:.4f}">{token}</span>'
        )
    return " ".join(parts)


def generate_explanation_report(
    attribution_results: dict[str, AttributionResult] | None = None,
    feature_importance: dict[str, Any] | None = None,
    chain_of_thought: dict[str, Any] | None = None,
    counterfactuals: list[dict[str, Any]] | None = None,
    title: str = "Explainability Report",
    output_path: str | Path | None = None,
) -> str:
    """Generate a comprehensive HTML explanation report.

    Args:
        attribution_results: Dict of method name to AttributionResult.
        feature_importance: Dict of method name to FeatureImportanceResult.
        chain_of_thought: Chain of thought dict.
        counterfactuals: List of counterfactual dicts.
        title: Report title.
        output_path: Optional output file path.

    Returns:
        HTML report string.
    """
    timestamp = datetime.now(timezone.utc).isoformat()

    # Build attribution charts
    attribution_sections = ""
    if attribution_results:
        for method, result in attribution_results.items():
            chart_html = _attribution_bar_chart(result, f"Token Attribution - {method}")
            highlight_html = _highlighted_text(result.tokens, result.attributions)
            attribution_sections += f"""
            <div class="chart-container">
                <h2>{method}</h2>
                <div class="highlight-box">{highlight_html}</div>
                {chart_html}
                <p class="meta">Predicted class: {result.predicted_class} (score: {result.predicted_score:.4f})</p>
            </div>"""

    # Build feature importance charts
    fi_sections = ""
    if feature_importance:
        for method, result in feature_importance.items():
            if hasattr(result, "features"):
                chart_html = _feature_importance_chart(result.features, result.importances, method)
            else:
                chart_html = _feature_importance_chart(
                    result.get("features", []),
                    result.get("importances", []),
                    method,
                )
            fi_sections += f'<div class="chart-container">{chart_html}</div>'

    # Chain of thought section
    cot_section = ""
    if chain_of_thought:
        steps_html = ""
        steps = chain_of_thought.get("steps", [])
        for step in steps:
            valid_class = "valid" if step.get("is_valid", True) else "invalid"
            steps_html += f"""
            <div class="step {valid_class}">
                <span class="step-num">Step {step.get('index', 0) + 1}</span>
                <span class="step-type badge">{step.get('step_type', 'unknown')}</span>
                <p>{step.get('text', '')}</p>
                <small>Confidence: {step.get('confidence', 1.0):.2f}
                {' | ' + step.get('validation_notes', '') if step.get('validation_notes') else ''}</small>
            </div>"""

        confidence = chain_of_thought.get("overall_confidence", 1.0)
        gauge_html = _confidence_gauge(confidence)
        cot_section = f"""
        <div class="chart-container">
            <h2>Chain of Thought Analysis</h2>
            {gauge_html}
            <div class="steps-container">{steps_html}</div>
            <p class="meta">{chain_of_thought.get('validation_summary', '')}</p>
        </div>"""

    # Counterfactuals section
    cf_section = ""
    if counterfactuals:
        rows = ""
        for cf in counterfactuals[:10]:
            rows += f"""<tr>
                <td>{cf.get('original_text', '')[:80]}</td>
                <td>{cf.get('counterfactual_text', '')[:80]}</td>
                <td>{cf.get('edit_distance', 'N/A')}</td>
                <td>{cf.get('original_class', '')} -> {cf.get('counterfactual_class', '')}</td>
            </tr>"""
        cf_section = f"""
        <div class="chart-container">
            <h2>Counterfactual Explanations</h2>
            <table>
                <thead><tr><th>Original</th><th>Counterfactual</th><th>Edit Distance</th><th>Class Change</th></tr></thead>
                <tbody>{rows}</tbody>
            </table>
        </div>"""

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
        header h1 {{ font-size: 2rem; }}
        .meta {{ opacity: 0.7; font-size: 0.9rem; margin-top: 0.5rem; }}
        .chart-container {{ background: white; border-radius: 12px; padding: 1.5rem;
                          box-shadow: 0 2px 10px rgba(0,0,0,0.08); margin-bottom: 2rem; }}
        .chart-container h2 {{ margin-bottom: 1rem; font-size: 1.3rem; }}
        .highlight-box {{ background: #f8f9fa; padding: 1rem; border-radius: 8px;
                        margin-bottom: 1rem; line-height: 2; }}
        table {{ width: 100%; border-collapse: collapse; }}
        th, td {{ padding: 0.75rem; text-align: left; border-bottom: 1px solid #ecf0f1; }}
        th {{ background: #f8f9fa; font-weight: 600; }}
        .steps-container {{ margin: 1rem 0; }}
        .step {{ padding: 0.75rem 1rem; margin: 0.5rem 0; border-radius: 8px;
               border-left: 4px solid #636EFA; background: #f8f9fa; }}
        .step.invalid {{ border-left-color: #E74C3C; background: #fef2f2; }}
        .step-num {{ font-weight: 700; margin-right: 0.5rem; }}
        .badge {{ padding: 0.2rem 0.5rem; border-radius: 12px; font-size: 0.75rem;
                background: #e8eaff; color: #636EFA; }}
        footer {{ text-align: center; padding: 2rem; color: #95a5a6; font-size: 0.85rem; }}
    </style>
</head>
<body>
    <div class="container">
        <header>
            <h1>{title}</h1>
            <div class="meta">Generated: {timestamp}</div>
        </header>
        {attribution_sections}
        {fi_sections}
        {cot_section}
        {cf_section}
        <footer><p>Responsible AI Toolkit - Explainability Report</p></footer>
    </div>
</body>
</html>"""

    if output_path:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(html, encoding="utf-8")

    return html
