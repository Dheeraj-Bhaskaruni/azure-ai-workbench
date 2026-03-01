"""Tests for model loading, adapter management, and export utilities."""

from __future__ import annotations

import json
import os
from unittest.mock import MagicMock, patch

import pytest

from src.config.settings import ModelConfig, QuantizationType
from src.models.model_card import ModelCardData, ModelCardGenerator
from src.models.model_loader import get_model_info


class TestModelConfig:
    def test_default_config(self):
        mc = ModelConfig()
        assert mc.name_or_path == "meta-llama/Llama-2-7b-hf"
        assert mc.quantization == QuantizationType.NONE

    def test_quantization_types(self):
        for qt in QuantizationType:
            mc = ModelConfig(quantization=qt)
            assert mc.quantization == qt


class TestGetModelInfo:
    def test_basic_info(self, mock_model):
        info = get_model_info(mock_model)
        assert "model_type" in info
        assert "total_parameters" in info
        assert "trainable_parameters" in info
        assert "trainable_percentage" in info


class TestModelCardGenerator:
    def test_generate_basic(self, tmp_dir):
        card_data = ModelCardData(
            model_name="test-model",
            base_model="gpt2",
            fine_tuning_strategy="lora",
            dataset_name="test-dataset",
            dataset_size=1000,
            training_config={"learning_rate": 2e-4, "epochs": 3},
            eval_results={"perplexity": 12.5, "bleu": 0.45},
        )

        generator = ModelCardGenerator()
        card = generator.generate(card_data)

        assert "test-model" in card
        assert "gpt2" in card
        assert "lora" in card
        assert "perplexity" in card

    def test_save_to_file(self, tmp_dir):
        card_data = ModelCardData(
            model_name="test-model",
            base_model="gpt2",
            fine_tuning_strategy="lora",
            dataset_name="test-dataset",
            dataset_size=100,
        )

        generator = ModelCardGenerator()
        output_path = os.path.join(tmp_dir, "MODEL_CARD.md")
        generator.generate(card_data, output_path=output_path)

        assert os.path.exists(output_path)
        with open(output_path) as f:
            content = f.read()
        assert "test-model" in content

    def test_generate_from_settings(self, sample_settings, tmp_dir):
        generator = ModelCardGenerator(sample_settings)
        output_path = os.path.join(tmp_dir, "MODEL_CARD.md")
        card = generator.generate_from_settings(
            sample_settings,
            eval_results={"perplexity": 10.5},
            output_path=output_path,
        )
        assert "gpt2" in card
        assert "perplexity" in card

    def test_empty_results(self):
        card_data = ModelCardData(
            model_name="empty-model",
            base_model="gpt2",
            fine_tuning_strategy="full",
            dataset_name="data",
            dataset_size=0,
        )
        generator = ModelCardGenerator()
        card = generator.generate(card_data)
        assert "empty-model" in card
