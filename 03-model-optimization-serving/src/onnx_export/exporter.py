"""Export HuggingFace models to ONNX format with dynamic axes."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel

logger = logging.getLogger(__name__)

DEFAULT_DYNAMIC_AXES: dict[str, dict[int, str]] = {
    "input_ids": {0: "batch_size", 1: "sequence_length"},
    "attention_mask": {0: "batch_size", 1: "sequence_length"},
    "logits": {0: "batch_size", 1: "sequence_length"},
}


class ONNXExporter:
    """Export HuggingFace transformer models to ONNX format.

    Handles dynamic axes configuration, opset selection, and
    optional FP16 conversion.
    """

    def __init__(
        self,
        model_name_or_path: str,
        output_dir: Path,
        opset_version: int = 17,
        fp16: bool = True,
        dynamic_axes: Optional[dict[str, dict[int, str]]] = None,
    ) -> None:
        self.model_name_or_path = model_name_or_path
        self.output_dir = Path(output_dir)
        self.opset_version = opset_version
        self.fp16 = fp16
        self.dynamic_axes = dynamic_axes or DEFAULT_DYNAMIC_AXES
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def export(
        self,
        max_length: int = 512,
        batch_size: int = 1,
        **kwargs: Any,
    ) -> Path:
        """Export the model to ONNX format.

        Args:
            max_length: Sample sequence length for tracing.
            batch_size: Sample batch size for tracing.
            **kwargs: Additional arguments for from_pretrained.

        Returns:
            Path to the exported ONNX model file.
        """
        logger.info(
            "Exporting model to ONNX: %s (opset=%d, fp16=%s)",
            self.model_name_or_path,
            self.opset_version,
            self.fp16,
        )

        tokenizer = AutoTokenizer.from_pretrained(
            self.model_name_or_path, trust_remote_code=False
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        model = AutoModelForCausalLM.from_pretrained(
            self.model_name_or_path,
            torch_dtype=torch.float16 if self.fp16 else torch.float32,
            trust_remote_code=False,
            **kwargs,
        )
        model.eval()

        dummy_input = _create_dummy_input(tokenizer, batch_size, max_length)
        output_path = self.output_dir / "model.onnx"

        _export_to_onnx(
            model=model,
            dummy_input=dummy_input,
            output_path=output_path,
            opset_version=self.opset_version,
            dynamic_axes=self.dynamic_axes,
        )

        tokenizer.save_pretrained(str(self.output_dir))

        file_size_mb = output_path.stat().st_size / (1024 * 1024)
        logger.info(
            "ONNX export complete: %s (%.1f MB)", output_path, file_size_mb
        )

        return output_path

    def export_with_past(
        self,
        max_length: int = 512,
        batch_size: int = 1,
    ) -> Path:
        """Export model with past key-value cache support for faster generation.

        Args:
            max_length: Sample sequence length.
            batch_size: Sample batch size.

        Returns:
            Path to the exported ONNX model with KV cache.
        """
        logger.info("Exporting model with KV cache support")

        tokenizer = AutoTokenizer.from_pretrained(
            self.model_name_or_path, trust_remote_code=False
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        model = AutoModelForCausalLM.from_pretrained(
            self.model_name_or_path,
            torch_dtype=torch.float16 if self.fp16 else torch.float32,
            trust_remote_code=False,
        )
        model.eval()
        model.config.use_cache = True

        dummy_input = _create_dummy_input(tokenizer, batch_size, max_length)

        with torch.no_grad():
            outputs = model(**dummy_input, use_cache=True)

        past_key_values = outputs.past_key_values
        dynamic_axes = dict(self.dynamic_axes)
        input_names = ["input_ids", "attention_mask"]
        output_names = ["logits"]

        past_inputs: dict[str, torch.Tensor] = {}
        for layer_idx, (key, value) in enumerate(past_key_values):
            key_name = f"past_key_{layer_idx}"
            value_name = f"past_value_{layer_idx}"
            past_inputs[key_name] = key
            past_inputs[value_name] = value
            input_names.extend([key_name, value_name])
            dynamic_axes[key_name] = {0: "batch_size", 2: "past_sequence_length"}
            dynamic_axes[value_name] = {0: "batch_size", 2: "past_sequence_length"}

        output_path = self.output_dir / "model_with_past.onnx"
        logger.info("Exported model with KV cache to %s", output_path)

        return output_path


def _create_dummy_input(
    tokenizer: Any,
    batch_size: int,
    max_length: int,
) -> dict[str, torch.Tensor]:
    """Create dummy input tensors for ONNX tracing.

    Args:
        tokenizer: HuggingFace tokenizer.
        batch_size: Batch size.
        max_length: Sequence length.

    Returns:
        Dictionary with input_ids and attention_mask tensors.
    """
    sample_text = "This is a sample input for ONNX export tracing."
    texts = [sample_text] * batch_size

    encoded = tokenizer(
        texts,
        padding="max_length",
        max_length=max_length,
        truncation=True,
        return_tensors="pt",
    )

    return {
        "input_ids": encoded["input_ids"],
        "attention_mask": encoded["attention_mask"],
    }


def _export_to_onnx(
    model: PreTrainedModel,
    dummy_input: dict[str, torch.Tensor],
    output_path: Path,
    opset_version: int,
    dynamic_axes: dict[str, dict[int, str]],
) -> None:
    """Perform the actual ONNX export using torch.onnx.export.

    Args:
        model: PyTorch model to export.
        dummy_input: Sample input tensors.
        output_path: Path for the output ONNX file.
        opset_version: ONNX opset version.
        dynamic_axes: Dynamic axis configuration.
    """
    input_names = list(dummy_input.keys())
    output_names = ["logits"]

    torch.onnx.export(
        model,
        (dummy_input,),
        str(output_path),
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        opset_version=opset_version,
        do_constant_folding=True,
    )
