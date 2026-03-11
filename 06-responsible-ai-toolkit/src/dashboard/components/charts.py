"""Reusable Plotly chart components: radar, heatmap, bar, distribution, gauge."""

from __future__ import annotations

from typing import Any, Sequence

import plotly.graph_objects as go


def create_radar_chart(
    categories: list[str],
    values: list[float],
    title: str = "Radar Chart",
    fill_color: str = "rgba(99, 110, 250, 0.3)",
    line_color: str = "#636EFA",
) -> go.Figure:
    """Create a radar (spider) chart.

    Args:
        categories: Category labels around the perimeter.
        values: Scores for each category (0-1).
        title: Chart title.
        fill_color: Fill color for the radar area.
        line_color: Line color for the radar border.

    Returns:
        Plotly Figure.
    """
    # Close the polygon
    cats = categories + [categories[0]]
    vals = values + [values[0]]

    fig = go.Figure(
        data=[
            go.Scatterpolar(
                r=vals,
                theta=cats,
                fill="toself",
                fillcolor=fill_color,
                line=dict(color=line_color, width=2),
                name="Score",
            )
        ]
    )
    fig.update_layout(
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 1]),
        ),
        title=title,
        template="plotly_white",
        height=450,
        showlegend=False,
    )
    return fig


def create_heatmap(
    z: list[list[float]],
    x_labels: list[str],
    y_labels: list[str],
    title: str = "Heatmap",
    colorscale: str = "RdYlGn",
    reverse_scale: bool = True,
) -> go.Figure:
    """Create a heatmap chart.

    Args:
        z: 2D data matrix (rows x cols).
        x_labels: Column labels.
        y_labels: Row labels.
        title: Chart title.
        colorscale: Plotly colorscale name.
        reverse_scale: Reverse the colorscale direction.

    Returns:
        Plotly Figure.
    """
    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=x_labels,
            y=y_labels,
            colorscale=colorscale,
            reversescale=reverse_scale,
            text=[[f"{v:.2f}" for v in row] for row in z],
            texttemplate="%{text}",
            colorbar=dict(title="Score"),
        )
    )
    fig.update_layout(
        title=title,
        template="plotly_white",
        height=400,
    )
    return fig


def create_bar_chart(
    categories: Sequence[str],
    values: Sequence[float],
    title: str = "Bar Chart",
    orientation: str = "v",
    color: str | list[str] | None = None,
    show_values: bool = True,
) -> go.Figure:
    """Create a bar chart.

    Args:
        categories: Category labels.
        values: Values for each category.
        title: Chart title.
        orientation: "v" for vertical, "h" for horizontal.
        color: Bar color(s). If None, uses default with positive/negative coloring.
        show_values: Show value labels on bars.

    Returns:
        Plotly Figure.
    """
    if color is None:
        color = ["#EF553B" if v < 0 else "#636EFA" for v in values]

    if orientation == "h":
        fig = go.Figure(
            data=[
                go.Bar(
                    x=list(values),
                    y=list(categories),
                    orientation="h",
                    marker_color=color,
                    text=[f"{v:.3f}" for v in values] if show_values else None,
                    textposition="auto",
                )
            ]
        )
        fig.update_layout(yaxis=dict(autorange="reversed"))
    else:
        fig = go.Figure(
            data=[
                go.Bar(
                    x=list(categories),
                    y=list(values),
                    marker_color=color,
                    text=[f"{v:.3f}" for v in values] if show_values else None,
                    textposition="auto",
                )
            ]
        )

    fig.update_layout(
        title=title,
        template="plotly_white",
        height=400,
    )
    return fig


def create_distribution_chart(
    values: Sequence[float],
    title: str = "Distribution",
    num_bins: int = 50,
    color: str = "#636EFA",
    show_kde: bool = True,
) -> go.Figure:
    """Create a histogram / distribution chart.

    Args:
        values: Data values.
        title: Chart title.
        num_bins: Number of histogram bins.
        color: Histogram bar color.
        show_kde: Whether to overlay a KDE curve estimate.

    Returns:
        Plotly Figure.
    """
    fig = go.Figure()

    fig.add_trace(
        go.Histogram(
            x=list(values),
            nbinsx=num_bins,
            marker_color=color,
            opacity=0.7,
            name="Distribution",
        )
    )

    if show_kde and len(values) > 10:
        import numpy as np

        arr = np.array(values)
        x_range = np.linspace(arr.min(), arr.max(), 200)

        # Simple Gaussian KDE approximation
        bandwidth = 1.06 * arr.std() * len(arr) ** (-0.2)
        if bandwidth > 0:
            kde = np.zeros_like(x_range)
            for val in arr:
                kde += np.exp(-0.5 * ((x_range - val) / bandwidth) ** 2)
            kde = kde / (len(arr) * bandwidth * np.sqrt(2 * np.pi))
            # Scale KDE to match histogram
            bin_width = (arr.max() - arr.min()) / num_bins if num_bins > 0 else 1
            kde_scaled = kde * len(arr) * bin_width

            fig.add_trace(
                go.Scatter(
                    x=x_range.tolist(),
                    y=kde_scaled.tolist(),
                    mode="lines",
                    line=dict(color="#EF553B", width=2),
                    name="KDE",
                )
            )

    fig.update_layout(
        title=title,
        xaxis_title="Value",
        yaxis_title="Count",
        template="plotly_white",
        height=400,
        barmode="overlay",
    )
    return fig


def create_gauge_chart(
    value: float,
    title: str = "Gauge",
    min_val: float = 0.0,
    max_val: float = 1.0,
    thresholds: list[tuple[float, float, str]] | None = None,
) -> go.Figure:
    """Create a gauge (speedometer) chart.

    Args:
        value: Current value.
        title: Chart title.
        min_val: Minimum gauge value.
        max_val: Maximum gauge value.
        thresholds: List of (start, end, color) tuples for gauge steps.
            If None, uses default green/yellow/orange/red.

    Returns:
        Plotly Figure.
    """
    if thresholds is None:
        range_size = max_val - min_val
        thresholds = [
            (min_val, min_val + range_size * 0.25, "#2ECC71"),
            (min_val + range_size * 0.25, min_val + range_size * 0.5, "#F1C40F"),
            (min_val + range_size * 0.5, min_val + range_size * 0.75, "#E67E22"),
            (min_val + range_size * 0.75, max_val, "#E74C3C"),
        ]

    steps = [
        {"range": [start, end], "color": color}
        for start, end, color in thresholds
    ]

    # Bar color based on value position
    normalized = (value - min_val) / (max_val - min_val) if max_val > min_val else 0
    if normalized <= 0.25:
        bar_color = "#2ECC71"
    elif normalized <= 0.5:
        bar_color = "#F1C40F"
    elif normalized <= 0.75:
        bar_color = "#E67E22"
    else:
        bar_color = "#E74C3C"

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=value,
            title={"text": title, "font": {"size": 16}},
            number={"font": {"size": 28}, "suffix": ""},
            gauge={
                "axis": {"range": [min_val, max_val], "tickwidth": 1},
                "bar": {"color": bar_color, "thickness": 0.75},
                "steps": steps,
                "threshold": {
                    "line": {"color": "black", "width": 2},
                    "thickness": 0.75,
                    "value": value,
                },
            },
        )
    )
    fig.update_layout(
        height=300,
        template="plotly_white",
        margin=dict(t=60, b=20, l=30, r=30),
    )
    return fig
