"""GGUF format conversion for llama.cpp compatible models."""

from __future__ import annotations

import logging
import shutil
import subprocess
from pathlib import Path
from typing import Any, Optional

from src.quantization.base import BaseQuantizer, QuantizationResult

logger = logging.getLogger(__name__)

GGUF_QUANT_TYPES = ("Q4_0", "Q4_K_M", "Q5_K_M", "Q8_0")


class GGUFConverter(BaseQuantizer):
    """Convert HuggingFace models to GGUF format with various quantization levels.

    Supported quantization types:
        - Q4_0: 4-bit quantization, basic
        - Q4_K_M: 4-bit K-quant, medium quality
        - Q5_K_M: 5-bit K-quant, medium quality
        - Q8_0: 8-bit quantization, near-lossless
    """

    def __init__(
        self,
        model_name_or_path: str,
        output_dir: Path,
        quant_type: str = "Q4_K_M",
        llama_cpp_path: Optional[Path] = None,
        device: str = "cpu",
    ) -> None:
        super().__init__(
            model_name_or_path=model_name_or_path,
            output_dir=output_dir,
            bits=_quant_type_to_bits(quant_type),
            device=device,
        )
        self.quant_type = quant_type
        self.llama_cpp_path = llama_cpp_path or Path("llama.cpp")

        if quant_type not in GGUF_QUANT_TYPES:
            raise ValueError(
                f"Unsupported GGUF quantization type: {quant_type}. "
                f"Supported: {GGUF_QUANT_TYPES}"
            )

    def quantize(
        self,
        calibration_data: Optional[list[str]] = None,
        **kwargs: Any,
    ) -> QuantizationResult:
        """Convert and quantize model to GGUF format.

        This performs two steps:
        1. Convert HF model to GGUF FP16 using convert_hf_to_gguf.py
        2. Quantize the GGUF file to the target quantization type

        Args:
            calibration_data: Not used for GGUF (kept for interface compatibility).
            **kwargs: Additional arguments.

        Returns:
            QuantizationResult with conversion details.
        """
        logger.info(
            "Starting GGUF conversion: model=%s, quant_type=%s",
            self.model_name_or_path,
            self.quant_type,
        )

        original_size = self._get_model_size_mb(Path(self.model_name_or_path))

        convert_script = self.llama_cpp_path / "convert_hf_to_gguf.py"
        quantize_binary = self.llama_cpp_path / "build" / "bin" / "llama-quantize"

        self._validate_tools(convert_script, quantize_binary)

        with self._timed_context() as timer:
            fp16_path = self.output_dir / "gguf-fp16.gguf"
            self._convert_to_gguf_fp16(convert_script, fp16_path)

            output_filename = f"model-{self.quant_type.lower()}.gguf"
            output_path = self.output_dir / output_filename
            self._quantize_gguf(quantize_binary, fp16_path, output_path)

            if fp16_path.exists():
                fp16_path.unlink()

        quantized_size = self._get_model_size_mb(output_path)
        compression = original_size / quantized_size if quantized_size > 0 else 0.0

        result = QuantizationResult(
            method="gguf",
            bits=self.bits,
            original_size_mb=original_size,
            quantized_size_mb=quantized_size,
            compression_ratio=compression,
            output_path=output_path,
            duration_seconds=timer.elapsed,
            metadata={
                "quant_type": self.quant_type,
                "format": "gguf",
            },
        )

        logger.info(
            "GGUF conversion complete: %.1fMB -> %.1fMB (%.1fx compression) in %.1fs",
            result.original_size_mb,
            result.quantized_size_mb,
            result.compression_ratio,
            result.duration_seconds,
        )

        return result

    def load_quantized(self, path: Optional[Path] = None) -> Path:
        """Return the path to the GGUF file for use with llama.cpp or ctransformers.

        Args:
            path: Explicit path to the GGUF file.

        Returns:
            Path to the GGUF model file.
        """
        if path is not None:
            return path
        output_filename = f"model-{self.quant_type.lower()}.gguf"
        return self.output_dir / output_filename

    def _validate_tools(self, convert_script: Path, quantize_binary: Path) -> None:
        """Validate that required llama.cpp tools are available."""
        if not convert_script.exists():
            raise FileNotFoundError(
                f"llama.cpp convert script not found at {convert_script}. "
                f"Please clone llama.cpp and set llama_cpp_path."
            )
        if not quantize_binary.exists():
            raise FileNotFoundError(
                f"llama-quantize binary not found at {quantize_binary}. "
                f"Please build llama.cpp first."
            )

    def _convert_to_gguf_fp16(self, convert_script: Path, output_path: Path) -> None:
        """Convert HuggingFace model to GGUF FP16 format."""
        logger.info("Converting to GGUF FP16: %s -> %s", self.model_name_or_path, output_path)

        cmd = [
            "python3",
            str(convert_script),
            str(self.model_name_or_path),
            "--outfile",
            str(output_path),
            "--outtype",
            "f16",
        ]

        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=False,
            timeout=3600,
        )

        if result.returncode != 0:
            raise RuntimeError(
                f"GGUF FP16 conversion failed:\nstdout: {result.stdout}\nstderr: {result.stderr}"
            )

    def _quantize_gguf(
        self, quantize_binary: Path, input_path: Path, output_path: Path
    ) -> None:
        """Quantize a GGUF FP16 file to the target quantization type."""
        logger.info(
            "Quantizing GGUF: %s -> %s (%s)", input_path, output_path, self.quant_type
        )

        cmd = [
            str(quantize_binary),
            str(input_path),
            str(output_path),
            self.quant_type,
        ]

        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=False,
            timeout=3600,
        )

        if result.returncode != 0:
            raise RuntimeError(
                f"GGUF quantization failed:\nstdout: {result.stdout}\nstderr: {result.stderr}"
            )


def _quant_type_to_bits(quant_type: str) -> int:
    """Map GGUF quant type to approximate bits."""
    mapping = {
        "Q4_0": 4,
        "Q4_K_M": 4,
        "Q5_K_M": 5,
        "Q8_0": 8,
    }
    return mapping.get(quant_type, 4)
