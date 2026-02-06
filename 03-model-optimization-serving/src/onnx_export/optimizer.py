"""ONNX graph optimizations for improved inference performance."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import onnx
from onnxruntime.transformers import optimizer as ort_optimizer
from onnxruntime.transformers.fusion_options import FusionOptions

logger = logging.getLogger(__name__)


class ONNXOptimizer:
    """Apply graph-level optimizations to ONNX models.

    Optimizations include:
    - Operator fusion (attention, layer norm, GELU, etc.)
    - Constant folding
    - Redundant node elimination
    - FP16 conversion
    """

    def __init__(
        self,
        model_type: str = "gpt2",
        num_heads: int = 32,
        hidden_size: int = 4096,
    ) -> None:
        self.model_type = model_type
        self.num_heads = num_heads
        self.hidden_size = hidden_size

    def optimize(
        self,
        input_path: Path,
        output_path: Optional[Path] = None,
        fp16: bool = True,
        optimization_level: int = 2,
        fuse_attention: bool = True,
        fuse_layer_norm: bool = True,
        fuse_gelu: bool = True,
    ) -> Path:
        """Optimize an ONNX model graph.

        Args:
            input_path: Path to the input ONNX model.
            output_path: Output path (defaults to input with _optimized suffix).
            fp16: Convert model to FP16 precision.
            optimization_level: ORT optimization level (0-2).
            fuse_attention: Enable attention fusion.
            fuse_layer_norm: Enable layer norm fusion.
            fuse_gelu: Enable GELU fusion.

        Returns:
            Path to the optimized ONNX model.
        """
        input_path = Path(input_path)
        if output_path is None:
            output_path = input_path.parent / f"{input_path.stem}_optimized.onnx"

        logger.info(
            "Optimizing ONNX model: %s -> %s (fp16=%s, level=%d)",
            input_path,
            output_path,
            fp16,
            optimization_level,
        )

        fusion_options = FusionOptions(self.model_type)
        fusion_options.enable_attention = fuse_attention
        fusion_options.enable_layer_norm = fuse_layer_norm
        fusion_options.enable_gelu = fuse_gelu

        optimized_model = ort_optimizer.optimize_model(
            str(input_path),
            model_type=self.model_type,
            num_heads=self.num_heads,
            hidden_size=self.hidden_size,
            optimization_options=fusion_options,
            opt_level=optimization_level,
        )

        if fp16:
            optimized_model.convert_float_to_float16(
                keep_io_types=True,
                use_symbolic_shape_infer=True,
            )
            logger.info("Converted model to FP16")

        optimized_model.save_model_to_file(str(output_path))

        original_size = input_path.stat().st_size / (1024 * 1024)
        optimized_size = output_path.stat().st_size / (1024 * 1024)

        logger.info(
            "Optimization complete: %.1f MB -> %.1f MB (%.1f%% reduction)",
            original_size,
            optimized_size,
            (1 - optimized_size / original_size) * 100 if original_size > 0 else 0,
        )

        return output_path

    def apply_quantization(
        self,
        input_path: Path,
        output_path: Optional[Path] = None,
        per_channel: bool = True,
        reduce_range: bool = False,
    ) -> Path:
        """Apply ONNX Runtime dynamic quantization.

        Args:
            input_path: Path to the ONNX model.
            output_path: Output path for quantized model.
            per_channel: Enable per-channel quantization.
            reduce_range: Use 7-bit range for better accuracy on some hardware.

        Returns:
            Path to the quantized ONNX model.
        """
        from onnxruntime.quantization import QuantType, quantize_dynamic

        input_path = Path(input_path)
        if output_path is None:
            output_path = input_path.parent / f"{input_path.stem}_quantized.onnx"

        logger.info(
            "Applying ONNX dynamic quantization: %s -> %s", input_path, output_path
        )

        quantize_dynamic(
            model_input=str(input_path),
            model_output=str(output_path),
            per_channel=per_channel,
            reduce_range=reduce_range,
            weight_type=QuantType.QInt8,
        )

        original_size = input_path.stat().st_size / (1024 * 1024)
        quantized_size = output_path.stat().st_size / (1024 * 1024)

        logger.info(
            "ONNX quantization complete: %.1f MB -> %.1f MB",
            original_size,
            quantized_size,
        )

        return output_path


def verify_onnx_model(model_path: Path) -> bool:
    """Verify that an ONNX model is well-formed.

    Args:
        model_path: Path to the ONNX model file.

    Returns:
        True if the model passes validation.
    """
    try:
        model = onnx.load(str(model_path))
        onnx.checker.check_model(model)
        logger.info("ONNX model validation passed: %s", model_path)
        return True
    except (onnx.checker.ValidationError, Exception) as e:
        logger.error("ONNX model validation failed: %s - %s", model_path, e)
        return False


def get_model_info(model_path: Path) -> dict[str, any]:
    """Extract metadata and structure info from an ONNX model.

    Args:
        model_path: Path to the ONNX model.

    Returns:
        Dict with model metadata (opset, inputs, outputs, size, node count).
    """
    model = onnx.load(str(model_path))

    inputs = []
    for inp in model.graph.input:
        shape = []
        for dim in inp.type.tensor_type.shape.dim:
            if dim.dim_param:
                shape.append(dim.dim_param)
            else:
                shape.append(dim.dim_value)
        inputs.append({"name": inp.name, "shape": shape})

    outputs = []
    for out in model.graph.output:
        shape = []
        for dim in out.type.tensor_type.shape.dim:
            if dim.dim_param:
                shape.append(dim.dim_param)
            else:
                shape.append(dim.dim_value)
        outputs.append({"name": out.name, "shape": shape})

    return {
        "opset_version": model.opset_import[0].version if model.opset_import else None,
        "ir_version": model.ir_version,
        "inputs": inputs,
        "outputs": outputs,
        "num_nodes": len(model.graph.node),
        "size_mb": model_path.stat().st_size / (1024 * 1024),
    }
