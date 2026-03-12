"""Tests for the dashboard chart components."""

from __future__ import annotations

import pytest
import plotly.graph_objects as go

from src.dashboard.components.charts import (
    create_bar_chart,
    create_distribution_chart,
    create_gauge_chart,
    create_heatmap,
    create_radar_chart,
)


class TestRadarChart:
    """Tests for the radar chart."""

    def test_creates_figure(self):
        fig = create_radar_chart(
            categories=["A", "B", "C", "D"],
            values=[0.8, 0.6, 0.9, 0.7],
        )
        assert isinstance(fig, go.Figure)

    def test_custom_title(self):
        fig = create_radar_chart(["A", "B", "C"], [0.5, 0.5, 0.5], title="Custom")
        assert fig.layout.title.text == "Custom"


class TestHeatmap:
    """Tests for the heatmap chart."""

    def test_creates_figure(self):
        fig = create_heatmap(
            z=[[0.1, 0.2], [0.3, 0.4]],
            x_labels=["X1", "X2"],
            y_labels=["Y1", "Y2"],
        )
        assert isinstance(fig, go.Figure)


class TestBarChart:
    """Tests for the bar chart."""

    def test_vertical_bar(self):
        fig = create_bar_chart(["A", "B", "C"], [1.0, 2.0, 3.0])
        assert isinstance(fig, go.Figure)

    def test_horizontal_bar(self):
        fig = create_bar_chart(["A", "B"], [1.0, -0.5], orientation="h")
        assert isinstance(fig, go.Figure)


class TestDistributionChart:
    """Tests for the distribution chart."""

    def test_creates_figure(self):
        import numpy as np
        values = np.random.randn(100).tolist()
        fig = create_distribution_chart(values)
        assert isinstance(fig, go.Figure)

    def test_without_kde(self):
        fig = create_distribution_chart([0.1, 0.2, 0.3], show_kde=False)
        assert isinstance(fig, go.Figure)


class TestGaugeChart:
    """Tests for the gauge chart."""

    def test_creates_figure(self):
        fig = create_gauge_chart(0.75, "Test Gauge")
        assert isinstance(fig, go.Figure)

    def test_custom_range(self):
        fig = create_gauge_chart(50, "Score", min_val=0, max_val=100)
        assert isinstance(fig, go.Figure)

    def test_custom_thresholds(self):
        fig = create_gauge_chart(
            0.5,
            "Custom",
            thresholds=[(0, 0.5, "green"), (0.5, 1.0, "red")],
        )
        assert isinstance(fig, go.Figure)
