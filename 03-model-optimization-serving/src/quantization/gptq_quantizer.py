"""GPTQ quantization using auto_gptq."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

import torch
from auto_gptq import AutoGPTQForCausalLM, BaseQuantizeConfig
from transformers import AutoTokenizer

from src.quantization.base import BaseQuantizer, QuantizationResult
from src.quantization.calibration import load_calibration_dataset

logger = logging.getLogger(__name__)


class GPTQQuantizer(BaseQuantizer):
    """GPTQ 4-bit/8-bit quantizer using auto_gptq with calibration data."""

    def __init__(
        self,
        model_name_or_path: str,
        output_dir: Path,
        bits: int = 4,
        group_size: int = 128,
        desc_act: bool = True,
        sym: bool = True,
        device: str = "auto",
        damp_percent: float = 0.01,
        true_sequential: bool = True,
    ) -> None:
        super().__init__(
            model_name_or_path=model_name_or_path,
            output_dir=output_dir,
            bits=bits,
            group_size=group_size,
            device=device,
        )
        self.desc_act = desc_act
        self.sym = sym
        self.damp_percent = damp_percent
        self.true_sequential = true_sequential

    def quantize(
        self,
        calibration_data: Optional[list[str]] = None,
        calibration_dataset: str = "wikitext",
        calibration_samples: int = 128,
        calibration_seq_len: int = 2048,
        **kwargs: Any,
    ) -> QuantizationResult:
        """Quantize the model using GPTQ.

        Args:
            calibration_data: Pre-tokenized calibration data. If None, loaded automatically.
            calibration_dataset: HuggingFace dataset for calibration.
            calibration_samples: Number of calibration samples.
            calibration_seq_len: Sequence length for calibration.
            **kwargs: Additional arguments passed to quantize().

        Returns:
            QuantizationResult with quantization details.
        """
        logger.info(
            "Starting GPTQ quantization: model=%s, bits=%d, group_size=%d",
            self.model_name_or_path,
            self.bits,
            self.group_size,
        )

        original_size = self._get_model_size_mb(Path(self.model_name_or_path))

        tokenizer = AutoTokenizer.from_pretrained(
            self.model_name_or_path, trust_remote_code=False
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        quantize_config = BaseQuantizeConfig(
            bits=self.bits,
            group_size=self.group_size,
            desc_act=self.desc_act,
            sym=self.sym,
            damp_percent=self.damp_percent,
            true_sequential=self.true_sequential,
        )

        with self._timed_context() as timer:
            model = AutoGPTQForCausalLM.from_pretrained(
                self.model_name_or_path,
                quantize_config=quantize_config,
                torch_dtype=torch.float16,
            )

            if calibration_data is None:
                calibration_data = load_calibration_dataset(
                    dataset_name=calibration_dataset,
                    tokenizer=tokenizer,
                    num_samples=calibration_samples,
                    seq_len=calibration_seq_len,
                )

            tokenized_data = _prepare_calibration_data(
                calibration_data, tokenizer, calibration_seq_len
            )

            model.quantize(tokenized_data, **kwargs)

            output_path = self.output_dir / f"gptq-{self.bits}bit"
            output_path.mkdir(parents=True, exist_ok=True)
            model.save_quantized(str(output_path))
            tokenizer.save_pretrained(str(output_path))

        quantized_size = self._get_model_size_mb(output_path)
        compression = original_size / quantized_size if quantized_size > 0 else 0.0

        result = QuantizationResult(
            method="gptq",
            bits=self.bits,
            original_size_mb=original_size,
            quantized_size_mb=quantized_size,
            compression_ratio=compression,
            output_path=output_path,
            duration_seconds=timer.elapsed,
            metadata={
                "group_size": self.group_size,
                "desc_act": self.desc_act,
                "sym": self.sym,
                "calibration_samples": calibration_samples,
                "damp_percent": self.damp_percent,
            },
        )

        logger.info(
            "GPTQ quantization complete: %.1fMB -> %.1fMB (%.1fx compression) in %.1fs",
            result.original_size_mb,
            result.quantized_size_mb,
            result.compression_ratio,
            result.duration_seconds,
        )

        return result

    def load_quantized(self, path: Optional[Path] = None) -> AutoGPTQForCausalLM:
        """Load a GPTQ-quantized model.

        Args:
            path: Path to quantized model directory.

        Returns:
            Loaded GPTQ model ready for inference.
        """
        load_path = path or (self.output_dir / f"gptq-{self.bits}bit")
        logger.info("Loading GPTQ model from %s", load_path)

        device = self._get_device()
        model = AutoGPTQForCausalLM.from_quantized(
            str(load_path),
            device=str(device),
            use_safetensors=True,
            trust_remote_code=False,
        )
        return model


def _prepare_calibration_data(
    texts: list[str],
    tokenizer: Any,
    max_length: int,
) -> list[dict[str, torch.Tensor]]:
    """Tokenize calibration texts into the format expected by auto_gptq.

    Args:
        texts: Raw text samples.
        tokenizer: HuggingFace tokenizer.
        max_length: Maximum sequence length.

    Returns:
        List of tokenized dictionaries with input_ids and attention_mask.
    """
    tokenized: list[dict[str, torch.Tensor]] = []
    for text in texts:
        encoded = tokenizer(
            text,
            truncation=True,
            max_length=max_length,
            padding=False,
            return_tensors="pt",
        )
        tokenized.append(
            {
                "input_ids": encoded["input_ids"],
                "attention_mask": encoded["attention_mask"],
            }
        )
    return tokenized
