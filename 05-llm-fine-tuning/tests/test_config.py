"""Tests for configuration settings and YAML loading."""

from __future__ import annotations

import os
import tempfile

import pytest
import yaml

from src.config.settings import (
    DataConfig,
    LoRAConfig,
    ModelConfig,
    PipelineSettings,
    TrainingConfig,
    TrainingStrategy,
    load_config,
)


class TestModelConfig:
    def test_default_values(self):
        mc = ModelConfig()
        assert mc.name_or_path == "meta-llama/Llama-2-7b-hf"
        assert mc.torch_dtype == "bfloat16"
        assert mc.gradient_checkpointing is True

    def test_dtype_validation(self):
        with pytest.raises(ValueError, match="torch_dtype"):
            ModelConfig(torch_dtype="invalid")

    def test_valid_dtypes(self):
        for dtype in ["float16", "bfloat16", "float32", "auto"]:
            mc = ModelConfig(torch_dtype=dtype)
            assert mc.torch_dtype == dtype


class TestLoRAConfig:
    def test_defaults(self):
        lc = LoRAConfig()
        assert lc.r == 16
        assert lc.lora_alpha == 32
        assert lc.bias == "none"

    def test_rank_bounds(self):
        LoRAConfig(r=1)
        LoRAConfig(r=256)
        with pytest.raises(ValueError):
            LoRAConfig(r=0)
        with pytest.raises(ValueError):
            LoRAConfig(r=257)

    def test_bias_validation(self):
        with pytest.raises(ValueError, match="bias"):
            LoRAConfig(bias="invalid")


class TestTrainingConfig:
    def test_precision_conflict(self):
        with pytest.raises(ValueError, match="bf16"):
            TrainingConfig(bf16=True, fp16=True)

    def test_default_strategy(self):
        tc = TrainingConfig()
        assert tc.strategy == TrainingStrategy.LORA


class TestDataConfig:
    def test_no_source_error(self):
        with pytest.raises(ValueError, match="dataset_name"):
            DataConfig()

    def test_with_dataset_name(self):
        dc = DataConfig(dataset_name="tatsu-lab/alpaca")
        assert dc.dataset_name == "tatsu-lab/alpaca"

    def test_with_local_path(self):
        dc = DataConfig(dataset_path="/path/to/data.jsonl")
        assert dc.dataset_path == "/path/to/data.jsonl"


class TestPipelineSettings:
    def test_from_yaml(self, sample_yaml_config):
        settings = PipelineSettings.from_yaml(sample_yaml_config)
        assert settings.model.name_or_path == "gpt2"
        assert settings.training.strategy == TrainingStrategy.LORA

    def test_to_yaml(self, sample_settings, tmp_dir):
        output_path = os.path.join(tmp_dir, "output_config.yaml")
        sample_settings.to_yaml(output_path)
        assert os.path.exists(output_path)

        # Reload and verify
        loaded = PipelineSettings.from_yaml(output_path)
        assert loaded.model.name_or_path == sample_settings.model.name_or_path

    def test_effective_batch_size(self, sample_settings):
        expected = (
            sample_settings.training.per_device_train_batch_size
            * sample_settings.training.gradient_accumulation_steps
            * sample_settings.distributed.num_gpus
        )
        assert sample_settings.effective_batch_size == expected

    def test_yaml_with_overrides(self, sample_yaml_config):
        settings = PipelineSettings.from_yaml_with_overrides(
            sample_yaml_config,
            overrides={"training": {"learning_rate": 1e-3}},
        )
        assert settings.training.learning_rate == 1e-3

    def test_missing_yaml_file(self):
        with pytest.raises(FileNotFoundError):
            PipelineSettings.from_yaml("/nonexistent/config.yaml")


class TestLoadConfig:
    def test_load_with_config_path(self, sample_yaml_config):
        settings = load_config(sample_yaml_config)
        assert settings.model.name_or_path == "gpt2"

    def test_load_defaults(self):
        settings = load_config()
        assert settings.model.name_or_path == "meta-llama/Llama-2-7b-hf"
