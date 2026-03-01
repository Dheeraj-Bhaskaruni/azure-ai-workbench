"""Tests for distributed training configuration."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from src.training.distributed import (
    estimate_memory,
    generate_launch_command,
    recommend_config,
)
from src.training.full_finetune import (
    generate_accelerate_config,
    generate_deepspeed_config,
    generate_fsdp_config,
)


class TestFSDPConfig:
    def test_generate_basic(self, sample_settings):
        config = generate_fsdp_config(sample_settings)
        assert "fsdp_sharding_strategy" in config
        assert config["fsdp_sharding_strategy"] == "FULL_SHARD"

    def test_cpu_offload(self, sample_settings):
        config = generate_fsdp_config(sample_settings, cpu_offload=True)
        assert config["fsdp_offload_params"] is True

    def test_size_based_wrap(self, sample_settings):
        config = generate_fsdp_config(
            sample_settings,
            auto_wrap_policy="SIZE_BASED_WRAP",
            min_num_params=1_000_000,
        )
        assert "fsdp_min_num_params" in config


class TestDeepSpeedConfig:
    def test_zero2(self, sample_settings):
        config = generate_deepspeed_config(sample_settings, zero_stage=2)
        assert config["zero_optimization"]["stage"] == 2
        assert "optimizer" in config
        assert "scheduler" in config

    def test_zero3_with_offload(self, sample_settings):
        config = generate_deepspeed_config(
            sample_settings,
            zero_stage=3,
            offload_optimizer=True,
            offload_params=True,
        )
        zero = config["zero_optimization"]
        assert zero["stage"] == 3
        assert "offload_optimizer" in zero
        assert "offload_param" in zero

    def test_save_to_file(self, sample_settings, tmp_dir):
        output_path = os.path.join(tmp_dir, "ds_config.json")
        config = generate_deepspeed_config(
            sample_settings,
            zero_stage=2,
            output_path=output_path,
        )
        assert os.path.exists(output_path)
        with open(output_path) as f:
            loaded = json.load(f)
        assert loaded["zero_optimization"]["stage"] == 2

    def test_bf16_config(self, sample_settings):
        sample_settings.training.bf16 = True
        sample_settings.training.fp16 = False
        config = generate_deepspeed_config(sample_settings)
        assert "bf16" in config
        assert config["bf16"]["enabled"] is True


class TestAccelerateConfig:
    def test_single_gpu(self):
        config = generate_accelerate_config(num_gpus=1)
        assert config["distributed_type"] == "NO"
        assert config["num_processes"] == 1

    def test_multi_gpu(self):
        config = generate_accelerate_config(num_gpus=4)
        assert config["distributed_type"] == "MULTI_GPU"
        assert config["num_processes"] == 4

    def test_fsdp(self):
        config = generate_accelerate_config(num_gpus=4, use_fsdp=True)
        assert config["distributed_type"] == "FSDP"
        assert "fsdp_config" in config

    def test_deepspeed(self):
        config = generate_accelerate_config(num_gpus=4, use_deepspeed=True)
        assert config["distributed_type"] == "DEEPSPEED"

    def test_save_to_file(self, tmp_dir):
        output_path = os.path.join(tmp_dir, "accelerate_config.yaml")
        config = generate_accelerate_config(num_gpus=2, output_path=output_path)
        assert os.path.exists(output_path)


class TestMemoryEstimation:
    def test_quantized_reduces_memory(self):
        est_none = estimate_memory("llama-2-7b", quantization="none")
        est_int4 = estimate_memory("llama-2-7b", quantization="int4")
        assert est_int4.model_params_gb < est_none.model_params_gb

    def test_gradient_checkpointing_effect(self):
        est_gc = estimate_memory("llama-2-7b", gradient_checkpointing=True)
        est_no_gc = estimate_memory("llama-2-7b", gradient_checkpointing=False)
        assert est_gc.activations_gb < est_no_gc.activations_gb

    def test_fits_in_memory_flag(self):
        est = estimate_memory("llama-2-7b", strategy="qlora", quantization="int4", gpu_memory_gb=24)
        assert est.fits_in_memory is True

    def test_large_model_doesnt_fit(self):
        est = estimate_memory("llama-2-70b", strategy="full", num_gpus=1, gpu_memory_gb=24)
        assert est.fits_in_memory is False


class TestRecommendConfig:
    def test_small_model(self):
        config = recommend_config("phi-2", num_gpus=1, gpu_memory_gb=24)
        assert "strategy" in config
        assert "per_device_batch_size" in config

    def test_respects_target_batch_size(self):
        config = recommend_config(
            "llama-2-7b", num_gpus=2, gpu_memory_gb=80, target_batch_size=64
        )
        assert config.get("effective_batch_size", 0) > 0
