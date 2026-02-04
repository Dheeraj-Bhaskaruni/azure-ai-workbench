"""AWQ quantization using autoawq."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

from awq import AutoAWQForCausalLM
from transformers import AutoTokenizer

from src.quantization.base import BaseQuantizer, QuantizationResult
from src.quantization.calibration import load_calibration_dataset

logger = logging.getLogger(__name__)


class AWQQuantizer(BaseQuantizer):
    """AWQ (Activation-aware Weight Quantization) quantizer using autoawq."""

    def __init__(
        self,
        model_name_or_path: str,
        output_dir: Path,
        bits: int = 4,
        group_size: int = 128,
        zero_point: bool = True,
        version: str = "gemm",
        device: str = "auto",
    ) -> None:
        super().__init__(
            model_name_or_path=model_name_or_path,
            output_dir=output_dir,
            bits=bits,
            group_size=group_size,
            device=device,
        )
        self.zero_point = zero_point
        self.version = version

    def quantize(
        self,
        calibration_data: Optional[list[str]] = None,
        calibration_dataset: str = "wikitext",
        calibration_samples: int = 128,
        calibration_seq_len: int = 2048,
        **kwargs: Any,
    ) -> QuantizationResult:
        """Quantize the model using AWQ.

        Args:
            calibration_data: Pre-loaded calibration text samples.
            calibration_dataset: HuggingFace dataset for calibration.
            calibration_samples: Number of calibration samples.
            calibration_seq_len: Sequence length for calibration.
            **kwargs: Additional arguments.

        Returns:
            QuantizationResult with quantization details.
        """
        logger.info(
            "Starting AWQ quantization: model=%s, bits=%d, group_size=%d",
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

        quant_config = {
            "zero_point": self.zero_point,
            "q_group_size": self.group_size,
            "w_bit": self.bits,
            "version": self.version,
        }

        with self._timed_context() as timer:
            model = AutoAWQForCausalLM.from_pretrained(
                self.model_name_or_path,
                trust_remote_code=False,
            )

            if calibration_data is None:
                calibration_data = load_calibration_dataset(
                    dataset_name=calibration_dataset,
                    tokenizer=tokenizer,
                    num_samples=calibration_samples,
                    seq_len=calibration_seq_len,
                )

            model.quantize(
                tokenizer,
                quant_config=quant_config,
                calib_data=calibration_data,
                **kwargs,
            )

            output_path = self.output_dir / f"awq-{self.bits}bit"
            output_path.mkdir(parents=True, exist_ok=True)
            model.save_quantized(str(output_path))
            tokenizer.save_pretrained(str(output_path))

        quantized_size = self._get_model_size_mb(output_path)
        compression = original_size / quantized_size if quantized_size > 0 else 0.0

        result = QuantizationResult(
            method="awq",
            bits=self.bits,
            original_size_mb=original_size,
            quantized_size_mb=quantized_size,
            compression_ratio=compression,
            output_path=output_path,
            duration_seconds=timer.elapsed,
            metadata={
                "group_size": self.group_size,
                "zero_point": self.zero_point,
                "version": self.version,
                "calibration_samples": calibration_samples,
            },
        )

        logger.info(
            "AWQ quantization complete: %.1fMB -> %.1fMB (%.1fx compression) in %.1fs",
            result.original_size_mb,
            result.quantized_size_mb,
            result.compression_ratio,
            result.duration_seconds,
        )

        return result

    def load_quantized(self, path: Optional[Path] = None) -> AutoAWQForCausalLM:
        """Load an AWQ-quantized model.

        Args:
            path: Path to quantized model directory.

        Returns:
            Loaded AWQ model ready for inference.
        """
        load_path = path or (self.output_dir / f"awq-{self.bits}bit")
        logger.info("Loading AWQ model from %s", load_path)

        model = AutoAWQForCausalLM.from_quantized(
            str(load_path),
            fuse_layers=True,
            trust_remote_code=False,
        )
        return model
