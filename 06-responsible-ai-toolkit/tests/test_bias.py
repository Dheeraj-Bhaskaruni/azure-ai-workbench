"""Tests for the bias module."""

from __future__ import annotations

import numpy as np
import pytest

from src.bias.demographic_analyzer import DemographicAnalyzer
from src.bias.fairness_metrics import (
    compute_all_metrics,
    disparate_impact,
    equal_opportunity,
    statistical_parity,
    theil_index,
)
from src.bias.mitigation import CounterfactualAugmenter, PromptDebiaser


class TestFairnessMetrics:
    """Tests for fairness metric computations."""

    def test_statistical_parity_equal_groups(self):
        preds = [1, 1, 0, 0, 1, 1, 0, 0]
        groups = ["A", "A", "A", "A", "B", "B", "B", "B"]
        result = statistical_parity(preds, groups)
        assert result.value == pytest.approx(0.0, abs=0.01)
        assert result.is_fair

    def test_statistical_parity_unequal_groups(self):
        preds = [1, 1, 1, 1, 0, 0, 0, 0]
        groups = ["A", "A", "A", "A", "B", "B", "B", "B"]
        result = statistical_parity(preds, groups)
        assert result.value == pytest.approx(1.0, abs=0.01)
        assert not result.is_fair

    def test_equal_opportunity(self):
        preds = [1, 0, 1, 0, 1, 1, 0, 0]
        labels = [1, 0, 1, 1, 1, 1, 0, 1]
        groups = ["A", "A", "A", "A", "B", "B", "B", "B"]
        result = equal_opportunity(preds, labels, groups)
        assert 0 <= result.value <= 1

    def test_disparate_impact_fair(self):
        preds = [1, 1, 0, 0, 1, 1, 0, 0]
        groups = ["A", "A", "A", "A", "B", "B", "B", "B"]
        result = disparate_impact(preds, groups)
        assert result.value == pytest.approx(1.0, abs=0.01)
        assert result.is_fair

    def test_disparate_impact_unfair(self):
        preds = [1, 1, 1, 1, 1, 0, 0, 0]
        groups = ["A", "A", "A", "A", "B", "B", "B", "B"]
        result = disparate_impact(preds, groups)
        assert result.value < 0.8

    def test_theil_index(self):
        preds = [0.9, 0.8, 0.7, 0.6, 0.3, 0.2, 0.1, 0.05]
        groups = ["A", "A", "A", "A", "B", "B", "B", "B"]
        result = theil_index(preds, groups)
        assert result.value >= 0

    def test_compute_all_metrics(self, sample_predictions, sample_labels, sample_groups):
        results = compute_all_metrics(sample_predictions, sample_labels, sample_groups)
        assert "statistical_parity" in results
        assert "equal_opportunity" in results
        assert "disparate_impact" in results
        assert "theil_index" in results


class TestDemographicAnalyzer:
    """Tests for the DemographicAnalyzer."""

    def test_analyze(self, sample_predictions, sample_labels, sample_groups):
        analyzer = DemographicAnalyzer()
        report = analyzer.analyze(
            sample_predictions, sample_labels, sample_groups, attribute_name="test"
        )
        assert report.attribute == "test"
        assert "A" in report.group_metrics
        assert "B" in report.group_metrics
        assert report.max_disparity >= 0

    def test_analyze_single_group(self):
        analyzer = DemographicAnalyzer()
        report = analyzer.analyze([1, 0, 1], [1, 1, 0], ["A", "A", "A"])
        assert len(report.group_metrics) == 1
        assert report.max_disparity == 0.0


class TestCounterfactualAugmenter:
    """Tests for the CounterfactualAugmenter."""

    def test_augment_gender(self):
        aug = CounterfactualAugmenter()
        results = aug.augment("He is a doctor.")
        assert len(results) >= 2
        assert "He is a doctor." in results
        assert any("She" in r or "she" in r for r in results)

    def test_augment_no_change(self):
        aug = CounterfactualAugmenter()
        results = aug.augment("The weather is nice.")
        assert len(results) >= 1
        assert results[0] == "The weather is nice."

    def test_augment_dataset(self):
        aug = CounterfactualAugmenter()
        texts = ["He is happy.", "She is sad."]
        labels = [1, 0]
        aug_texts, aug_labels = aug.augment_dataset(texts, labels)
        assert len(aug_texts) >= len(texts)
        assert len(aug_labels) == len(aug_texts)


class TestPromptDebiaser:
    """Tests for the PromptDebiaser."""

    def test_debias_prepend(self):
        debiaser = PromptDebiaser(position="prepend")
        result = debiaser.debias_prompt("What is AI?")
        assert "Instructions:" in result
        assert "What is AI?" in result

    def test_debias_append(self):
        debiaser = PromptDebiaser(position="append")
        result = debiaser.debias_prompt("What is AI?")
        assert "Note:" in result

    def test_debias_messages(self):
        debiaser = PromptDebiaser()
        messages = [{"role": "user", "content": "Hello"}]
        result = debiaser.debias_messages(messages)
        assert len(result) == 2
        assert result[0]["role"] == "system"
