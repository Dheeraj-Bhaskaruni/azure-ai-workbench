"""Model loading with quantization, device mapping, and LoRA support.

Provides unified model loading across different architectures with
automatic configuration of quantization, attention implementation,
and memory management.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Union

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizer,
)

from src.config.logging_config import get_logger
from src.config.settings import ModelConfig, PipelineSettings, QuantizationType

logger = get_logger(__name__)

DTYPE_MAP = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
    "auto": "auto",
}


def load_model(
    settings: Union[PipelineSettings, ModelConfig],
    model_class=None,
) -> PreTrainedModel:
    """Load a model with the specified configuration.

    Args:
        settings: Pipeline settings or ModelConfig.
        model_class: Optional model class override.

    Returns:
        Loaded PreTrainedModel.
    """
    if isinstance(settings, PipelineSettings):
        mc = settings.model
    else:
        mc = settings

    model_class = model_class or AutoModelForCausalLM

    kwargs: Dict[str, Any] = {
        "pretrained_model_name_or_path": mc.name_or_path,
        "trust_remote_code": mc.trust_remote_code,
        "use_cache": mc.use_cache,
    }

    if mc.revision:
        kwargs["revision"] = mc.revision

    # Dtype
    if mc.torch_dtype != "auto":
        kwargs["torch_dtype"] = DTYPE_MAP.get(mc.torch_dtype, torch.bfloat16)
    else:
        kwargs["torch_dtype"] = "auto"

    # Attention implementation
    if mc.attn_implementation:
        kwargs["attn_implementation"] = mc.attn_implementation

    # Quantization
    quant_config = _get_quantization_config(mc.quantization)
    if quant_config:
        kwargs["quantization_config"] = quant_config

    # Device map
    if mc.quantization != QuantizationType.NONE:
        kwargs["device_map"] = mc.device_map
    elif isinstance(mc.device_map, str) and mc.device_map != "auto":
        kwargs["device_map"] = mc.device_map
    else:
        kwargs["device_map"] = mc.device_map

    # Max memory
    if mc.max_memory:
        kwargs["max_memory"] = mc.max_memory

    logger.info(
        "model_loading",
        model=mc.name_or_path,
        dtype=mc.torch_dtype,
        quantization=mc.quantization.value,
        attn=mc.attn_implementation,
    )

    try:
        model = model_class.from_pretrained(**kwargs)
    except Exception as e:
        # Fallback: remove flash attention if not supported
        if "flash" in str(e).lower():
            logger.warning("flash_attention_fallback", error=str(e))
            kwargs.pop("attn_implementation", None)
            model = model_class.from_pretrained(**kwargs)
        else:
            raise

    param_count = sum(p.numel() for p in model.parameters())
    logger.info(
        "model_loaded",
        model=mc.name_or_path,
        parameters=param_count,
        parameters_billions=round(param_count / 1e9, 2),
    )

    return model


def load_tokenizer(
    settings: Union[PipelineSettings, ModelConfig],
    padding_side: str = "right",
) -> PreTrainedTokenizer:
    """Load and configure a tokenizer.

    Args:
        settings: Pipeline settings or ModelConfig.
        padding_side: Padding side ('right' for training, 'left' for generation).

    Returns:
        Configured tokenizer.
    """
    if isinstance(settings, PipelineSettings):
        mc = settings.model
    else:
        mc = settings

    tokenizer = AutoTokenizer.from_pretrained(
        mc.name_or_path,
        revision=mc.revision,
        trust_remote_code=mc.trust_remote_code,
        padding_side=padding_side,
    )

    # Ensure pad token exists
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
        logger.info("pad_token_set", token=tokenizer.pad_token)

    logger.info(
        "tokenizer_loaded",
        model=mc.name_or_path,
        vocab_size=tokenizer.vocab_size,
        padding_side=padding_side,
    )
    return tokenizer


def load_model_and_tokenizer(
    settings: Union[PipelineSettings, ModelConfig],
    for_training: bool = True,
) -> tuple:
    """Load both model and tokenizer.

    Args:
        settings: Pipeline settings.
        for_training: If True, configure for training (right padding, no cache).

    Returns:
        Tuple of (model, tokenizer).
    """
    padding_side = "right" if for_training else "left"
    tokenizer = load_tokenizer(settings, padding_side=padding_side)
    model = load_model(settings)
    return model, tokenizer


def _get_quantization_config(quant_type: QuantizationType):
    """Create quantization config if needed."""
    if quant_type == QuantizationType.NONE:
        return None

    if quant_type == QuantizationType.INT4:
        from transformers import BitsAndBytesConfig

        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )

    if quant_type == QuantizationType.INT8:
        from transformers import BitsAndBytesConfig

        return BitsAndBytesConfig(load_in_8bit=True)

    if quant_type in (QuantizationType.GPTQ, QuantizationType.AWQ):
        # GPTQ and AWQ models are pre-quantized; no extra config needed
        logger.info("pre_quantized_model", type=quant_type.value)
        return None

    return None


def get_model_info(model: PreTrainedModel) -> Dict[str, Any]:
    """Get detailed model information.

    Args:
        model: A loaded model.

    Returns:
        Dict with model architecture details.
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    info = {
        "model_type": model.config.model_type if hasattr(model.config, "model_type") else "unknown",
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
        "trainable_percentage": round(trainable_params / total_params * 100, 4) if total_params > 0 else 0,
        "hidden_size": getattr(model.config, "hidden_size", None),
        "num_layers": getattr(model.config, "num_hidden_layers", None),
        "num_attention_heads": getattr(model.config, "num_attention_heads", None),
        "vocab_size": getattr(model.config, "vocab_size", None),
        "max_position_embeddings": getattr(model.config, "max_position_embeddings", None),
        "dtype": str(next(iter(model.parameters())).dtype),
    }

    return info
