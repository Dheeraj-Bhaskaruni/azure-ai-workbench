"""Distributed training utilities: FSDP, DeepSpeed, and Accelerate configs.

Provides configuration generation, memory estimation, and launch helpers
for multi-GPU training.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from src.config.logging_config import get_logger
from src.config.settings import PipelineSettings

logger = get_logger(__name__)


@dataclass
class MemoryEstimate:
    """GPU memory estimate for a training configuration."""

    model_params_gb: float
    optimizer_states_gb: float
    gradients_gb: float
    activations_gb: float
    total_gb: float
    per_gpu_gb: float
    fits_in_memory: bool
    recommendation: str


# Common model sizes (parameters in billions)
MODEL_SIZES: Dict[str, float] = {
    "llama-2-7b": 7.0,
    "llama-2-13b": 13.0,
    "llama-2-70b": 70.0,
    "llama-3-8b": 8.0,
    "llama-3-70b": 70.0,
    "mistral-7b": 7.3,
    "mixtral-8x7b": 46.7,
    "phi-2": 2.7,
    "phi-3-mini": 3.8,
    "gemma-2b": 2.5,
    "gemma-7b": 8.5,
    "qwen-7b": 7.7,
    "falcon-7b": 7.0,
    "falcon-40b": 40.0,
}


def estimate_memory(
    model_name_or_size: str,
    strategy: str = "lora",
    num_gpus: int = 1,
    batch_size: int = 4,
    max_seq_length: int = 2048,
    lora_r: int = 16,
    quantization: str = "none",
    gradient_checkpointing: bool = True,
    gpu_memory_gb: float = 80.0,
) -> MemoryEstimate:
    """Estimate GPU memory requirements for training.

    Args:
        model_name_or_size: Model name or size in billions of parameters.
        strategy: Training strategy (lora, qlora, full).
        num_gpus: Number of GPUs.
        batch_size: Per-device batch size.
        max_seq_length: Maximum sequence length.
        lora_r: LoRA rank.
        quantization: Quantization type.
        gradient_checkpointing: Whether gradient checkpointing is enabled.
        gpu_memory_gb: Available GPU memory in GB.

    Returns:
        MemoryEstimate with detailed breakdown.
    """
    # Determine model size in billions
    try:
        model_params_b = float(model_name_or_size)
    except (ValueError, TypeError):
        model_lower = model_name_or_size.lower()
        model_params_b = None
        for key, size in MODEL_SIZES.items():
            if key in model_lower:
                model_params_b = size
                break
        if model_params_b is None:
            model_params_b = 7.0  # Default assumption

    # Bytes per parameter based on dtype/quantization
    if quantization == "int4":
        bytes_per_param = 0.5
    elif quantization == "int8":
        bytes_per_param = 1.0
    else:
        bytes_per_param = 2.0  # bf16/fp16

    # Model parameters memory
    model_params_gb = model_params_b * 1e9 * bytes_per_param / 1e9

    # Optimizer states
    if strategy == "full":
        # AdamW: 2x model size for optimizer states (momentum + variance)
        trainable_params_gb = model_params_b * 1e9 * 4 / 1e9  # fp32 for optim
        optimizer_states_gb = trainable_params_gb * 2
    elif strategy in ("lora", "qlora"):
        # Only LoRA parameters need optimizer states
        # Rough estimate: LoRA params are ~1-3% of model
        lora_ratio = (lora_r * 2) / 4096  # approximate
        trainable_gb = model_params_b * 1e9 * lora_ratio * 4 / 1e9
        optimizer_states_gb = trainable_gb * 2
    else:
        optimizer_states_gb = 0

    # Gradients memory
    if strategy == "full":
        gradients_gb = model_params_b * 1e9 * 2 / 1e9  # fp16 gradients
    else:
        gradients_gb = optimizer_states_gb * 0.25  # Only for trainable params

    # Activation memory (rough estimate)
    # Approximate hidden_size from model size: hidden ~ 4096 * sqrt(params_b / 7)
    approx_hidden = 4096 * (model_params_b / 7.0) ** 0.5
    activation_factor = 1.0 if gradient_checkpointing else 3.0
    activations_gb = (
        batch_size
        * max_seq_length
        * approx_hidden
        * 2  # bytes per element (bf16)
        * activation_factor
        / 1e9
    )

    total_gb = model_params_gb + optimizer_states_gb + gradients_gb + activations_gb
    per_gpu_gb = total_gb / num_gpus

    fits = per_gpu_gb < gpu_memory_gb * 0.9  # 90% threshold

    # Recommendation
    if fits:
        recommendation = f"Configuration fits in {num_gpus}x {gpu_memory_gb}GB GPUs"
    elif per_gpu_gb < gpu_memory_gb * 1.2:
        recommendation = (
            "Tight fit. Consider reducing batch_size or enabling gradient checkpointing"
        )
    else:
        if strategy == "full":
            recommendation = "Consider using LoRA/QLoRA or adding more GPUs"
        elif quantization == "none":
            recommendation = "Consider using QLoRA (4-bit quantization)"
        else:
            recommendation = f"Need more GPUs. Estimated {math.ceil(total_gb / (gpu_memory_gb * 0.9))} GPUs required"

    estimate = MemoryEstimate(
        model_params_gb=round(model_params_gb, 2),
        optimizer_states_gb=round(optimizer_states_gb, 2),
        gradients_gb=round(gradients_gb, 2),
        activations_gb=round(activations_gb, 2),
        total_gb=round(total_gb, 2),
        per_gpu_gb=round(per_gpu_gb, 2),
        fits_in_memory=fits,
        recommendation=recommendation,
    )

    logger.info(
        "memory_estimated",
        model=model_name_or_size,
        strategy=strategy,
        total_gb=estimate.total_gb,
        per_gpu_gb=estimate.per_gpu_gb,
        fits=fits,
    )
    return estimate


def recommend_config(
    model_name: str,
    num_gpus: int = 1,
    gpu_memory_gb: float = 80.0,
    target_batch_size: int = 32,
) -> Dict[str, Any]:
    """Recommend optimal training configuration based on hardware.

    Args:
        model_name: Model identifier.
        num_gpus: Available GPUs.
        gpu_memory_gb: Per-GPU memory in GB.
        target_batch_size: Desired effective batch size.

    Returns:
        Recommended configuration dict.
    """
    # Try strategies in order of preference
    strategies = [
        ("full", "none"),
        ("lora", "none"),
        ("qlora", "int4"),
    ]

    for strategy, quant in strategies:
        for batch_size in [8, 4, 2, 1]:
            estimate = estimate_memory(
                model_name,
                strategy=strategy,
                num_gpus=num_gpus,
                batch_size=batch_size,
                quantization=quant,
                gpu_memory_gb=gpu_memory_gb,
            )

            if estimate.fits_in_memory:
                grad_accum = max(1, target_batch_size // (batch_size * num_gpus))

                config = {
                    "strategy": strategy,
                    "quantization": quant,
                    "per_device_batch_size": batch_size,
                    "gradient_accumulation_steps": grad_accum,
                    "effective_batch_size": batch_size * num_gpus * grad_accum,
                    "estimated_memory_per_gpu_gb": estimate.per_gpu_gb,
                    "distributed": _recommend_distributed(
                        strategy, num_gpus, quant
                    ),
                }

                logger.info(
                    "config_recommended",
                    strategy=strategy,
                    batch_size=batch_size,
                    memory_gb=estimate.per_gpu_gb,
                )
                return config

    return {
        "strategy": "qlora",
        "quantization": "int4",
        "per_device_batch_size": 1,
        "gradient_accumulation_steps": target_batch_size,
        "note": "Minimum configuration. May still require more GPU memory.",
    }


def _recommend_distributed(
    strategy: str, num_gpus: int, quantization: str
) -> Dict[str, Any]:
    """Recommend distributed training strategy."""
    if num_gpus == 1:
        return {"type": "none"}

    if strategy == "full":
        return {
            "type": "fsdp",
            "sharding_strategy": "FULL_SHARD",
            "auto_wrap_policy": "TRANSFORMER_BASED_WRAP",
        }

    if strategy in ("lora", "qlora"):
        if num_gpus <= 4:
            return {"type": "ddp"}
        return {
            "type": "fsdp",
            "sharding_strategy": "SHARD_GRAD_OP",
        }

    return {"type": "ddp"}


def generate_launch_command(
    script_path: str,
    config_path: str,
    num_gpus: int = 1,
    num_nodes: int = 1,
    distributed_type: str = "auto",
    master_port: int = 29500,
    deepspeed_config: Optional[str] = None,
) -> str:
    """Generate the appropriate launch command for distributed training.

    Args:
        script_path: Training script path.
        config_path: Config file path.
        num_gpus: GPUs per node.
        num_nodes: Number of nodes.
        distributed_type: Distributed framework.
        master_port: Master port for communication.
        deepspeed_config: DeepSpeed config path.

    Returns:
        Shell command string.
    """
    if num_gpus == 1 and num_nodes == 1:
        return f"python {script_path} --config {config_path}"

    if distributed_type == "deepspeed" and deepspeed_config:
        return (
            f"deepspeed --num_gpus={num_gpus} "
            f"--num_nodes={num_nodes} "
            f"--master_port={master_port} "
            f"{script_path} --config {config_path} "
            f"--deepspeed {deepspeed_config}"
        )

    # Default: use torchrun / accelerate
    if distributed_type in ("fsdp", "auto"):
        return (
            f"torchrun --nproc_per_node={num_gpus} "
            f"--nnodes={num_nodes} "
            f"--master_port={master_port} "
            f"{script_path} --config {config_path}"
        )

    return (
        f"accelerate launch --num_processes={num_gpus * num_nodes} "
        f"--num_machines={num_nodes} "
        f"--main_process_port={master_port} "
        f"{script_path} --config {config_path}"
    )
