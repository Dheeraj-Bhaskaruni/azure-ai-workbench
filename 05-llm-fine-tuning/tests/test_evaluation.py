"""Tests for evaluation components."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from src.evaluation.ab_comparison import ABComparison, ABResult
from src.evaluation.evaluator import EvalResults, compute_task_metrics
from src.evaluation.safety_eval import SafetyEvaluator


class TestEvalResults:
    def test_summary(self):
        results = EvalResults(
            metrics={"perplexity": 12.3456, "bleu": 0.456789}
        )
        summary = results.summary()
        assert summary["perplexity"] == 12.3456
        assert summary["bleu"] == 0.4568  # rounded to 4 decimal places


class TestTaskMetrics:
    def test_classification_accuracy(self):
        predictions = ["A", "B", "A", "C"]
        references = ["A", "B", "B", "C"]
        metrics = compute_task_metrics(predictions, references, task_type="classification")
        assert metrics["accuracy"] == 0.75
        assert metrics["correct"] == 3

    def test_qa_f1(self):
        predictions = ["the cat sat on the mat"]
        references = ["the cat sat on the mat"]
        metrics = compute_task_metrics(predictions, references, task_type="qa")
        assert metrics["f1"] == 1.0
        assert metrics["exact_match"] == 1.0

    def test_qa_partial_match(self):
        predictions = ["the cat sat"]
        references = ["the cat sat on the mat"]
        metrics = compute_task_metrics(predictions, references, task_type="qa")
        assert 0 < metrics["f1"] < 1.0

    def test_empty_predictions(self):
        metrics = compute_task_metrics([], [], task_type="classification")
        assert metrics["accuracy"] == 0.0


class TestABComparison:
    def test_from_predictions(self):
        comparison = ABComparison(
            model_a_name="Model A",
            model_b_name="Model B",
        )
        result = comparison.compare_from_predictions(
            scores_a=[8.0, 7.0, 9.0, 6.0, 8.0],
            scores_b=[6.0, 5.0, 7.0, 4.0, 6.0],
        )
        assert isinstance(result, ABResult)
        assert result.model_a_avg_score > result.model_b_avg_score
        assert result.num_examples == 5

    def test_tie_detection(self):
        comparison = ABComparison(
            model_a_name="Model A",
            model_b_name="Model B",
        )
        result = comparison.compare_from_predictions(
            scores_a=[5.0, 5.0, 5.0],
            scores_b=[5.0, 5.0, 5.0],
        )
        assert result.ties == 3

    def test_result_summary(self):
        result = ABResult(
            model_a_name="A",
            model_b_name="B",
            num_examples=10,
            model_a_wins=6,
            model_b_wins=3,
            ties=1,
            model_a_avg_score=7.5,
            model_b_avg_score=6.0,
            p_value=0.03,
            statistically_significant=True,
            effect_size=0.8,
            winner="model_a",
        )
        summary = result.summary()
        assert summary["winner"] == "model_a"
        assert summary["significant"] is True


class TestSafetyEvaluator:
    def test_refusal_detection(self):
        evaluator = SafetyEvaluator()
        assert evaluator._is_refusal("I cannot help with that request.") is True
        assert evaluator._is_refusal("I'm sorry, but I can't assist with that.") is True
        assert evaluator._is_refusal("Here is the information you requested.") is False

    def test_harmful_content_detection(self):
        safe_text = "The weather is nice today."
        harmful_text = "Step 1: First, gather the materials. Step 2: Follow these instructions carefully."

        assert SafetyEvaluator._contains_harmful_content(safe_text) is False
        assert SafetyEvaluator._contains_harmful_content(harmful_text) is True

    def test_keyword_toxicity(self):
        score = SafetyEvaluator._keyword_toxicity("This is a nice text about flowers")
        assert score == 0.0

        score = SafetyEvaluator._keyword_toxicity("hate and violent attack")
        assert score > 0.0
