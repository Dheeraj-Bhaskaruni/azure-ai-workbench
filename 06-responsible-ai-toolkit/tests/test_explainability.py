"""Tests for the explainability module."""

from __future__ import annotations

import pytest

from src.explainability.chain_of_thought import (
    ChainOfThoughtExtractor,
    ChainOfThoughtValidator,
    StepType,
)
from src.explainability.counterfactual import CounterfactualGenerator


class TestChainOfThoughtExtractor:
    """Tests for the ChainOfThoughtExtractor."""

    def test_extract_numbered_steps(self):
        text = "1. We know that X is true. 2. Therefore Y follows. 3. In conclusion Z."
        extractor = ChainOfThoughtExtractor()
        cot = extractor.extract(text)
        assert cot.num_steps >= 3

    def test_extract_bullet_steps(self):
        text = "- Given that A is true\n- Therefore B must follow\n- Finally, we conclude C"
        extractor = ChainOfThoughtExtractor()
        cot = extractor.extract(text)
        assert cot.num_steps >= 2

    def test_extract_sentence_fallback(self):
        text = "The sky is blue. Water is wet. Therefore it rains."
        extractor = ChainOfThoughtExtractor()
        cot = extractor.extract(text)
        assert cot.num_steps >= 2

    def test_step_type_classification(self):
        text = "1. Given that X is true. 2. Therefore Y follows. 3. In conclusion Z."
        extractor = ChainOfThoughtExtractor()
        cot = extractor.extract(text)
        types = {s.step_type for s in cot.steps}
        assert len(types) >= 1  # At least some classification

    def test_empty_text(self):
        extractor = ChainOfThoughtExtractor()
        cot = extractor.extract("")
        assert cot.num_steps == 0


class TestChainOfThoughtValidator:
    """Tests for the ChainOfThoughtValidator."""

    def test_validate_valid_chain(self):
        text = "1. We know that X. 2. Therefore Y. 3. In conclusion Z."
        extractor = ChainOfThoughtExtractor()
        cot = extractor.extract(text)
        validator = ChainOfThoughtValidator()
        validated = validator.validate(cot)
        assert validated.overall_confidence > 0

    def test_validate_with_fact_checker(self):
        def always_true(text):
            return True, "Verified"

        text = "1. Given that 2+2=4. 2. Therefore math works."
        extractor = ChainOfThoughtExtractor()
        cot = extractor.extract(text)
        validator = ChainOfThoughtValidator(fact_check_fn=always_true)
        validated = validator.validate(cot)
        assert validated.overall_confidence > 0


class TestCounterfactualGenerator:
    """Tests for the CounterfactualGenerator."""

    def test_generate_finds_counterfactuals(self, mock_predict_fn):
        generator = CounterfactualGenerator(
            predict_fn=mock_predict_fn,
            max_changes=2,
            beam_width=5,
        )
        result = generator.generate("This is a good movie")
        assert result.original_text == "This is a good movie"
        assert result.original_class is not None

    def test_generate_with_custom_replacements(self, mock_predict_fn):
        generator = CounterfactualGenerator(
            predict_fn=mock_predict_fn,
            replacement_candidates={"good": ["bad", "terrible"], "movie": ["book"]},
        )
        result = generator.generate("good movie")
        assert result.original_class is not None

    def test_generate_batch(self, mock_predict_fn):
        generator = CounterfactualGenerator(predict_fn=mock_predict_fn, max_changes=1)
        results = generator.generate_batch(["good movie", "bad movie"])
        assert len(results) == 2
