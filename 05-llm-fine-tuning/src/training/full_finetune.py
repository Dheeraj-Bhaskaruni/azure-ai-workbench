"""Full fine-tuning configuration with FSDP and DeepSpeed support.

Generates distributed training configs for full parameter fine-tuning
of large language models across multiple GPUs.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

from src.config.logging_config import get_logger
from src.config.settings import DistributedConfig, PipelineSettings

logger = get_logger(__name__)


def generate_fsdp_config(
    settings: PipelineSettings,
    cpu_offload: bool = False,
    backward_prefetch: str = "BACKWARD_PRE",
    sharding_strategy: str = "FULL_SHARD",
    auto_wrap_policy: str = "TRANSFORMER_BASED_WRAP",
    min_num_params: int = 1_000_000,
) -> Dict[str, Any]:
    """Generate FSDP configuration for PyTorch FSDP training.

    Args:
        settings: Pipeline settings.
        cpu_offload: Enable CPU offloading for parameter/gradient storage.
        backward_prefetch: Prefetch strategy for backward pass.
        sharding_strategy: FSDP sharding strategy.
        auto_wrap_policy: Auto wrap policy for module wrapping.
        min_num_params: Minimum params for TRANSFORMER_BASED_WRAP.

    Returns:
        FSDP config dict compatible with HuggingFace TrainingArguments.
    """
    config = {
        "fsdp_sharding_strategy": sharding_strategy,
        "fsdp_auto_wrap_policy": auto_wrap_policy,
        "fsdp_backward_prefetch": backward_prefetch,
        "fsdp_state_dict_type": "SHARDED_STATE_DICT",
        "fsdp_offload_params": cpu_offload,
        "fsdp_cpu_ram_efficient_loading": True,
        "fsdp_sync_module_states": True,
        "fsdp_use_orig_params": True,
        "fsdp_forward_prefetch": True,
    }

    if auto_wrap_policy == "SIZE_BASED_WRAP":
        config["fsdp_min_num_params"] = min_num_params

    if settings.training.bf16:
        config["fsdp_transformer_layer_cls_to_wrap"] = _get_transformer_layer_cls(
            settings.model.name_or_path
        )

    logger.info(
        "fsdp_config_generated",
        sharding=sharding_strategy,
        offload=cpu_offload,
    )
    return config


def generate_deepspeed_config(
    settings: PipelineSettings,
    zero_stage: int = 2,
    offload_optimizer: bool = False,
    offload_params: bool = False,
    output_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Generate DeepSpeed ZeRO configuration.

    Args:
        settings: Pipeline settings.
        zero_stage: ZeRO optimization stage (1, 2, or 3).
        offload_optimizer: Offload optimizer states to CPU.
        offload_params: Offload parameters to CPU (ZeRO-3 only).
        output_path: Optional path to save config as JSON.

    Returns:
        DeepSpeed config dict.
    """
    tc = settings.training
    effective_batch_size = settings.effective_batch_size

    config: Dict[str, Any] = {
        "train_batch_size": effective_batch_size,
        "train_micro_batch_size_per_gpu": tc.per_device_train_batch_size,
        "gradient_accumulation_steps": tc.gradient_accumulation_steps,
        "gradient_clipping": tc.max_grad_norm,
        "steps_per_print": tc.logging_steps,
        "wall_clock_breakdown": False,
    }

    # Precision
    if tc.bf16:
        config["bf16"] = {"enabled": True}
    elif tc.fp16:
        config["fp16"] = {
            "enabled": True,
            "loss_scale": 0,
            "loss_scale_window": 1000,
            "initial_scale_power": 16,
            "hysteresis": 2,
            "min_loss_scale": 1,
        }

    # ZeRO configuration
    zero_config: Dict[str, Any] = {
        "stage": zero_stage,
        "allgather_partitions": True,
        "allgather_bucket_size": 5e8,
        "overlap_comm": True,
        "reduce_scatter": True,
        "reduce_bucket_size": 5e8,
        "contiguous_gradients": True,
    }

    if zero_stage >= 2:
        zero_config["round_robin_gradients"] = True

    if offload_optimizer:
        zero_config["offload_optimizer"] = {
            "device": "cpu",
            "pin_memory": True,
        }

    if zero_stage == 3:
        zero_config["stage3_max_live_parameters"] = 1e9
        zero_config["stage3_max_reuse_distance"] = 1e9
        zero_config["stage3_prefetch_bucket_size"] = 5e8
        zero_config["stage3_param_persistence_threshold"] = 1e6
        zero_config["stage3_gather_16bit_weights_on_model_save"] = True

        if offload_params:
            zero_config["offload_param"] = {
                "device": "cpu",
                "pin_memory": True,
            }

    config["zero_optimization"] = zero_config

    # Optimizer
    config["optimizer"] = {
        "type": "AdamW",
        "params": {
            "lr": tc.learning_rate,
            "betas": [0.9, 0.999],
            "eps": 1e-8,
            "weight_decay": tc.weight_decay,
        },
    }

    # Scheduler
    config["scheduler"] = {
        "type": "WarmupDecayLR",
        "params": {
            "warmup_min_lr": 0,
            "warmup_max_lr": tc.learning_rate,
            "warmup_num_steps": max(
                tc.warmup_steps,
                int(tc.warmup_ratio * tc.max_steps) if tc.max_steps > 0 else 100,
            ),
            "total_num_steps": tc.max_steps if tc.max_steps > 0 else 10000,
        },
    }

    # Activation checkpointing
    if settings.model.gradient_checkpointing:
        config["activation_checkpointing"] = {
            "partition_activations": True,
            "cpu_checkpointing": offload_params,
            "contiguous_memory_optimization": True,
            "number_checkpoints": None,
            "synchronize_checkpoint_boundary": False,
        }

    # Save config
    if output_path:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(config, f, indent=2)
        logger.info("deepspeed_config_saved", path=str(path))

    logger.info(
        "deepspeed_config_generated",
        zero_stage=zero_stage,
        offload_optimizer=offload_optimizer,
        offload_params=offload_params,
    )
    return config


def generate_accelerate_config(
    num_gpus: int = 1,
    mixed_precision: str = "bf16",
    gradient_accumulation_steps: int = 4,
    use_fsdp: bool = False,
    use_deepspeed: bool = False,
    deepspeed_config_path: Optional[str] = None,
    output_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Generate Accelerate configuration YAML.

    Args:
        num_gpus: Number of GPUs.
        mixed_precision: Mixed precision mode.
        gradient_accumulation_steps: Gradient accumulation steps.
        use_fsdp: Use FSDP.
        use_deepspeed: Use DeepSpeed.
        deepspeed_config_path: Path to DeepSpeed config.
        output_path: Save path.

    Returns:
        Accelerate config dict.
    """
    config = {
        "compute_environment": "LOCAL_MACHINE",
        "distributed_type": "NO",
        "mixed_precision": mixed_precision,
        "num_machines": 1,
        "num_processes": num_gpus,
        "gradient_accumulation_steps": gradient_accumulation_steps,
        "use_cpu": False,
    }

    if num_gpus > 1:
        config["distributed_type"] = "MULTI_GPU"

    if use_fsdp:
        config["distributed_type"] = "FSDP"
        config["fsdp_config"] = {
            "fsdp_sharding_strategy": "FULL_SHARD",
            "fsdp_auto_wrap_policy": "TRANSFORMER_BASED_WRAP",
            "fsdp_backward_prefetch_policy": "BACKWARD_PRE",
            "fsdp_offload_params": False,
            "fsdp_state_dict_type": "SHARDED_STATE_DICT",
        }

    if use_deepspeed:
        config["distributed_type"] = "DEEPSPEED"
        if deepspeed_config_path:
            config["deepspeed_config"] = {"deepspeed_config_file": deepspeed_config_path}

    if output_path:
        import yaml

        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            yaml.dump(config, f, default_flow_style=False)
        logger.info("accelerate_config_saved", path=str(path))

    return config


def _get_transformer_layer_cls(model_name: str) -> Optional[str]:
    """Determine the transformer layer class name for FSDP wrapping."""
    model_lower = model_name.lower()

    layer_map = {
        "llama": "LlamaDecoderLayer",
        "mistral": "MistralDecoderLayer",
        "phi": "PhiDecoderLayer",
        "gpt_neox": "GPTNeoXLayer",
        "gpt2": "GPT2Block",
        "bloom": "BloomBlock",
        "falcon": "FalconDecoderLayer",
        "mpt": "MPTBlock",
        "gemma": "GemmaDecoderLayer",
        "qwen": "QWenBlock",
    }

    for key, cls_name in layer_map.items():
        if key in model_lower:
            return cls_name

    return None
