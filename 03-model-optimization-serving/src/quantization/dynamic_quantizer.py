"""PyTorch dynamic quantization for CPU inference."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

import torch
import torch.quantization
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.quantization.base import BaseQuantizer, QuantizationResult

logger = logging.getLogger(__name__)


class DynamicQuantizer(BaseQuantizer):
    """PyTorch dynamic quantization targeting CPU inference.

    Dynamic quantization quantizes weights statically and activations dynamically
    at runtime. Best suited for CPU deployment where GPU is unavailable.
    """

    def __init__(
        self,
        model_name_or_path: str,
        output_dir: Path,
        bits: int = 8,
        dtype: torch.dtype = torch.qint8,
        device: str = "cpu",
    ) -> None:
        super().__init__(
            model_name_or_path=model_name_or_path,
            output_dir=output_dir,
            bits=bits,
            device=device,
        )
        self.dtype = dtype

    def quantize(
        self,
        calibration_data: Optional[list[str]] = None,
        **kwargs: Any,
    ) -> QuantizationResult:
        """Apply PyTorch dynamic quantization to the model.

        Dynamic quantization does not require calibration data. The
        calibration_data parameter is accepted for interface compatibility.

        Args:
            calibration_data: Not used (interface compatibility).
            **kwargs: Additional arguments for from_pretrained.

        Returns:
            QuantizationResult with quantization details.
        """
        logger.info(
            "Starting dynamic quantization: model=%s, bits=%d",
            self.model_name_or_path,
            self.bits,
        )

        original_size = self._get_model_size_mb(Path(self.model_name_or_path))

        with self._timed_context() as timer:
            model = AutoModelForCausalLM.from_pretrained(
                self.model_name_or_path,
                torch_dtype=torch.float32,
                device_map="cpu",
                trust_remote_code=False,
                **kwargs,
            )
            tokenizer = AutoTokenizer.from_pretrained(
                self.model_name_or_path, trust_remote_code=False
            )
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token

            quantized_model = torch.quantization.quantize_dynamic(
                model,
                {torch.nn.Linear},
                dtype=self.dtype,
            )

            output_path = self.output_dir / f"dynamic-{self.bits}bit"
            output_path.mkdir(parents=True, exist_ok=True)

            torch.save(quantized_model.state_dict(), output_path / "model.pt")
            quantized_model.config.save_pretrained(str(output_path))
            tokenizer.save_pretrained(str(output_path))

            _save_quantization_config(output_path, self.bits, self.dtype)

        quantized_size = self._get_model_size_mb(output_path)
        compression = original_size / quantized_size if quantized_size > 0 else 0.0

        result = QuantizationResult(
            method="dynamic",
            bits=self.bits,
            original_size_mb=original_size,
            quantized_size_mb=quantized_size,
            compression_ratio=compression,
            output_path=output_path,
            duration_seconds=timer.elapsed,
            metadata={
                "dtype": str(self.dtype),
                "quantized_layers": "torch.nn.Linear",
            },
        )

        logger.info(
            "Dynamic quantization complete: %.1fMB -> %.1fMB (%.1fx compression) in %.1fs",
            result.original_size_mb,
            result.quantized_size_mb,
            result.compression_ratio,
            result.duration_seconds,
        )

        return result

    def load_quantized(self, path: Optional[Path] = None) -> torch.nn.Module:
        """Load a dynamically quantized model.

        Args:
            path: Path to the quantized model directory.

        Returns:
            Loaded quantized PyTorch model.
        """
        load_path = path or (self.output_dir / f"dynamic-{self.bits}bit")
        logger.info("Loading dynamic quantized model from %s", load_path)

        model = AutoModelForCausalLM.from_pretrained(
            str(load_path),
            torch_dtype=torch.float32,
            device_map="cpu",
            trust_remote_code=False,
        )

        quantized_model = torch.quantization.quantize_dynamic(
            model,
            {torch.nn.Linear},
            dtype=self.dtype,
        )

        state_dict_path = load_path / "model.pt"
        if state_dict_path.exists():
            state_dict = torch.load(state_dict_path, map_location="cpu", weights_only=True)
            quantized_model.load_state_dict(state_dict)

        return quantized_model


def _save_quantization_config(output_path: Path, bits: int, dtype: torch.dtype) -> None:
    """Save quantization metadata to a JSON file."""
    import json

    config = {
        "quantization_method": "dynamic",
        "bits": bits,
        "dtype": str(dtype),
        "quantized_layers": ["torch.nn.Linear"],
        "framework": "pytorch",
    }

    config_path = output_path / "quantization_config.json"
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2)
