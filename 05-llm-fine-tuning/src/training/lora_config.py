"""LoRA and QLoRA configuration utilities.

Creates PEFT configurations for parameter-efficient fine-tuning
with automatic target module detection per model architecture.
"""

from __future__ import annotations

from typing import Dict, List, Optional

from src.config.logging_config import get_logger
from src.config.settings import LoRAConfig

logger = get_logger(__name__)

# Target module mappings for common architectures
MODEL_TARGET_MODULES: Dict[str, List[str]] = {
    "llama": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "mistral": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "phi": ["q_proj", "k_proj", "v_proj", "dense", "fc1", "fc2"],
    "gpt2": ["c_attn", "c_proj", "c_fc"],
    "gpt_neox": ["query_key_value", "dense", "dense_h_to_4h", "dense_4h_to_h"],
    "bloom": ["query_key_value", "dense", "dense_h_to_4h", "dense_4h_to_h"],
    "falcon": ["query_key_value", "dense", "dense_h_to_4h", "dense_4h_to_h"],
    "mpt": ["Wqkv", "out_proj", "up_proj", "down_proj"],
    "gemma": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "qwen": ["c_attn", "c_proj", "w1", "w2"],
    "starcoder": ["c_attn", "c_proj", "c_fc"],
    "codellama": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
}


def get_target_modules(
    model_name_or_path: str,
    custom_modules: Optional[List[str]] = None,
) -> List[str]:
    """Determine target modules for LoRA based on model architecture.

    Args:
        model_name_or_path: Model identifier to detect architecture.
        custom_modules: Override with custom module names.

    Returns:
        List of module names to target.
    """
    if custom_modules:
        return custom_modules

    model_name_lower = model_name_or_path.lower()

    for arch_name, modules in MODEL_TARGET_MODULES.items():
        if arch_name in model_name_lower:
            logger.info(
                "target_modules_detected",
                architecture=arch_name,
                modules=modules,
            )
            return modules

    # Default: target attention projections
    default_modules = ["q_proj", "v_proj"]
    logger.warning(
        "target_modules_fallback",
        model=model_name_or_path,
        modules=default_modules,
    )
    return default_modules


def create_lora_config(lora_settings: LoRAConfig, model_name: Optional[str] = None):
    """Create a PEFT LoraConfig from settings.

    Args:
        lora_settings: LoRA configuration.
        model_name: Model name for auto target module detection.

    Returns:
        peft.LoraConfig instance.
    """
    from peft import LoraConfig, TaskType

    target_modules = lora_settings.target_modules
    if target_modules is None and model_name:
        target_modules = get_target_modules(model_name)

    task_type_map = {
        "CAUSAL_LM": TaskType.CAUSAL_LM,
        "SEQ_2_SEQ_LM": TaskType.SEQ_2_SEQ_LM,
        "TOKEN_CLS": TaskType.TOKEN_CLS,
        "SEQ_CLS": TaskType.SEQ_CLS,
    }

    config = LoraConfig(
        r=lora_settings.r,
        lora_alpha=lora_settings.lora_alpha,
        lora_dropout=lora_settings.lora_dropout,
        target_modules=target_modules,
        bias=lora_settings.bias,
        task_type=task_type_map.get(lora_settings.task_type, TaskType.CAUSAL_LM),
        modules_to_save=lora_settings.modules_to_save,
        use_rslora=lora_settings.use_rslora,
        use_dora=lora_settings.use_dora,
    )

    logger.info(
        "lora_config_created",
        r=config.r,
        alpha=config.lora_alpha,
        dropout=config.lora_dropout,
        target_modules=target_modules,
    )
    return config


def create_qlora_config(lora_settings: LoRAConfig, model_name: Optional[str] = None):
    """Create a PEFT LoraConfig for QLoRA (used with 4-bit quantized models).

    Same as LoRA config, but intended to be paired with BitsAndBytes 4-bit quantization.

    Args:
        lora_settings: LoRA configuration.
        model_name: Model name for auto target module detection.

    Returns:
        peft.LoraConfig instance configured for QLoRA.
    """
    config = create_lora_config(lora_settings, model_name)
    logger.info("qlora_config_created", msg="Pair with 4-bit quantized model")
    return config


def create_quantization_config(
    quantization_type: str = "int4",
    compute_dtype: str = "bfloat16",
    use_double_quant: bool = True,
    quant_type: str = "nf4",
):
    """Create BitsAndBytes quantization config.

    Args:
        quantization_type: 'int4' or 'int8'.
        compute_dtype: Compute dtype for 4-bit quantization.
        use_double_quant: Enable double quantization.
        quant_type: Quantization type ('nf4' or 'fp4').

    Returns:
        BitsAndBytesConfig instance.
    """
    import torch
    from transformers import BitsAndBytesConfig

    dtype_map = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }

    if quantization_type == "int4":
        config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=dtype_map.get(compute_dtype, torch.bfloat16),
            bnb_4bit_use_double_quant=use_double_quant,
            bnb_4bit_quant_type=quant_type,
        )
    elif quantization_type == "int8":
        config = BitsAndBytesConfig(load_in_8bit=True)
    else:
        raise ValueError(f"Unsupported quantization type: {quantization_type}")

    logger.info(
        "quantization_config_created",
        type=quantization_type,
        compute_dtype=compute_dtype,
    )
    return config


def estimate_lora_parameters(
    model_hidden_size: int,
    lora_r: int,
    num_target_modules: int,
    num_layers: int,
) -> Dict[str, int]:
    """Estimate the number of trainable parameters for a LoRA configuration.

    Args:
        model_hidden_size: Hidden size of the base model.
        lora_r: LoRA rank.
        num_target_modules: Number of target modules per layer.
        num_layers: Number of transformer layers.

    Returns:
        Dict with parameter count estimates.
    """
    params_per_module = 2 * model_hidden_size * lora_r  # A and B matrices
    total_lora_params = params_per_module * num_target_modules * num_layers

    return {
        "params_per_module": params_per_module,
        "total_lora_params": total_lora_params,
        "total_lora_params_millions": round(total_lora_params / 1e6, 2),
    }
