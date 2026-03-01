"""Tests for training components: LoRA config, callbacks, distributed."""

from __future__ import annotations

import json
import os
import tempfile
from unittest.mock import MagicMock, patch

import pytest

from src.config.settings import LoRAConfig, PipelineSettings
from src.training.callbacks import (
    EarlyStoppingCallback,
    EvalLoggingCallback,
    GPUMemoryCallback,
    TrainingSpeedCallback,
    get_default_callbacks,
)
from src.training.distributed import (
    MemoryEstimate,
    estimate_memory,
    generate_launch_command,
    recommend_config,
)
from src.training.lora_config import (
    create_lora_config,
    estimate_lora_parameters,
    get_target_modules,
)


class TestTargetModules:
    def test_llama(self):
        modules = get_target_modules("meta-llama/Llama-2-7b-hf")
        assert "q_proj" in modules
        assert "v_proj" in modules

    def test_mistral(self):
        modules = get_target_modules("mistralai/Mistral-7B-v0.1")
        assert "q_proj" in modules

    def test_gpt2(self):
        modules = get_target_modules("gpt2")
        assert "c_attn" in modules

    def test_custom_override(self):
        modules = get_target_modules("any_model", custom_modules=["custom_layer"])
        assert modules == ["custom_layer"]

    def test_unknown_fallback(self):
        modules = get_target_modules("unknown-architecture-xyz")
        assert len(modules) > 0  # Should return defaults


class TestCreateLoRAConfig:
    @patch("peft.LoraConfig")
    def test_create_basic(self, mock_lora_config):
        lora_settings = LoRAConfig(
            r=16,
            lora_alpha=32,
            target_modules=["q_proj", "v_proj"],
        )
        create_lora_config(lora_settings)
        mock_lora_config.assert_called_once()


class TestEstimateLoRAParams:
    def test_basic_estimate(self):
        result = estimate_lora_parameters(
            model_hidden_size=4096,
            lora_r=16,
            num_target_modules=7,
            num_layers=32,
        )
        assert "total_lora_params" in result
        assert result["total_lora_params"] > 0
        assert "total_lora_params_millions" in result


class TestEarlyStoppingCallback:
    def test_improvement_resets_patience(self):
        callback = EarlyStoppingCallback(patience=3, metric_name="eval_loss")
        state = MagicMock()
        state.global_step = 100
        control = MagicMock()

        # First eval: sets baseline
        callback.on_evaluate(None, state, control, metrics={"eval_loss": 1.0})
        assert callback.best_value == 1.0

        # Improvement
        callback.on_evaluate(None, state, control, metrics={"eval_loss": 0.5})
        assert callback.wait_count == 0

    def test_triggers_stop(self):
        callback = EarlyStoppingCallback(patience=2, metric_name="eval_loss")
        state = MagicMock()
        state.global_step = 100
        control = MagicMock()
        control.should_training_stop = False

        callback.on_evaluate(None, state, control, metrics={"eval_loss": 1.0})
        callback.on_evaluate(None, state, control, metrics={"eval_loss": 1.0})
        callback.on_evaluate(None, state, control, metrics={"eval_loss": 1.0})
        assert control.should_training_stop is True


class TestEvalLoggingCallback:
    def test_logs_metrics(self, tmp_dir):
        metrics_file = os.path.join(tmp_dir, "metrics.json")
        callback = EvalLoggingCallback(metrics_file=metrics_file)
        state = MagicMock()
        state.global_step = 100
        state.epoch = 1.5

        callback.on_evaluate(None, state, None, metrics={"eval_loss": 0.5})
        assert len(callback.all_metrics) == 1
        assert os.path.exists(metrics_file)


class TestMemoryEstimation:
    def test_lora_estimate(self):
        estimate = estimate_memory(
            "llama-2-7b",
            strategy="lora",
            num_gpus=1,
            batch_size=4,
        )
        assert isinstance(estimate, MemoryEstimate)
        assert estimate.total_gb > 0
        assert estimate.per_gpu_gb > 0

    def test_qlora_estimate(self):
        estimate = estimate_memory(
            "llama-2-7b",
            strategy="qlora",
            quantization="int4",
            num_gpus=1,
        )
        assert estimate.model_params_gb < 7.0  # Should be quantized

    def test_multi_gpu_reduces_per_gpu(self):
        est1 = estimate_memory("llama-2-7b", num_gpus=1)
        est2 = estimate_memory("llama-2-7b", num_gpus=4)
        assert est2.per_gpu_gb < est1.per_gpu_gb

    def test_unknown_model_defaults(self):
        estimate = estimate_memory("completely-unknown-model")
        assert estimate.total_gb > 0


class TestRecommendConfig:
    def test_basic_recommendation(self):
        config = recommend_config("llama-2-7b", num_gpus=1, gpu_memory_gb=24)
        assert "strategy" in config
        assert "per_device_batch_size" in config

    def test_large_model_recommendation(self):
        config = recommend_config("llama-2-70b", num_gpus=1, gpu_memory_gb=24)
        assert config["strategy"] in ("lora", "qlora")


class TestLaunchCommand:
    def test_single_gpu(self):
        cmd = generate_launch_command("train.py", "config.yaml", num_gpus=1)
        assert "python" in cmd
        assert "train.py" in cmd

    def test_multi_gpu_torchrun(self):
        cmd = generate_launch_command("train.py", "config.yaml", num_gpus=4)
        assert "torchrun" in cmd
        assert "nproc_per_node=4" in cmd

    def test_deepspeed(self):
        cmd = generate_launch_command(
            "train.py", "config.yaml",
            num_gpus=4,
            distributed_type="deepspeed",
            deepspeed_config="ds_config.json",
        )
        assert "deepspeed" in cmd


class TestDefaultCallbacks:
    def test_creates_callbacks(self):
        callbacks = get_default_callbacks()
        assert len(callbacks) >= 3
        types = [type(c).__name__ for c in callbacks]
        assert "EvalLoggingCallback" in types
        assert "EarlyStoppingCallback" in types
        assert "GPUMemoryCallback" in types
