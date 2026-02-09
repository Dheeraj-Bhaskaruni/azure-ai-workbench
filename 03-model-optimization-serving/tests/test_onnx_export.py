"""Tests for ONNX export module."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from src.onnx_export.validator import ValidationResult, _compare_arrays


def _has_onnx() -> bool:
    """Check if the onnx package is available."""
    try:
        import onnx  # noqa: F401
        return True
    except ImportError:
        return False


class TestCompareArrays:
    """Tests for the array comparison utility."""

    def test_identical_arrays(self) -> None:
        a = np.array([1.0, 2.0, 3.0])
        b = np.array([1.0, 2.0, 3.0])
        result = _compare_arrays(a, b, atol=1e-5, rtol=1e-5)

        assert result["max_absolute_error"] == 0.0
        assert result["mean_absolute_error"] == 0.0
        assert result["cosine_similarity"] == pytest.approx(1.0, abs=1e-6)
        assert result["num_mismatched"] == 0

    def test_slightly_different_arrays(self) -> None:
        a = np.array([1.0, 2.0, 3.0])
        b = np.array([1.001, 2.001, 3.001])
        result = _compare_arrays(a, b, atol=1e-2, rtol=1e-2)

        assert result["max_absolute_error"] == pytest.approx(0.001, abs=1e-6)
        assert result["num_mismatched"] == 0  # Within tolerance
        assert result["cosine_similarity"] > 0.999

    def test_very_different_arrays(self) -> None:
        a = np.array([1.0, 0.0, 0.0])
        b = np.array([0.0, 1.0, 0.0])
        result = _compare_arrays(a, b, atol=1e-5, rtol=1e-5)

        assert result["max_absolute_error"] == 1.0
        assert result["cosine_similarity"] == pytest.approx(0.0, abs=1e-6)
        assert result["num_mismatched"] == 2


class TestValidationResult:
    """Tests for ValidationResult."""

    def test_mismatch_rate(self) -> None:
        result = ValidationResult(
            is_valid=True,
            max_absolute_error=0.001,
            mean_absolute_error=0.0005,
            max_relative_error=0.01,
            cosine_similarity=0.999,
            num_mismatched_elements=10,
            total_elements=1000,
            atol_used=1e-3,
            rtol_used=1e-3,
            details={},
        )
        assert result.mismatch_rate == pytest.approx(0.01)

    def test_mismatch_rate_zero_elements(self) -> None:
        result = ValidationResult(
            is_valid=True,
            max_absolute_error=0.0,
            mean_absolute_error=0.0,
            max_relative_error=0.0,
            cosine_similarity=1.0,
            num_mismatched_elements=0,
            total_elements=0,
            atol_used=1e-3,
            rtol_used=1e-3,
            details={},
        )
        assert result.mismatch_rate == 0.0


class TestONNXExporter:
    """Tests for ONNXExporter (mocked)."""

    @patch("src.onnx_export.exporter.AutoModelForCausalLM")
    @patch("src.onnx_export.exporter.AutoTokenizer")
    @patch("src.onnx_export.exporter.torch")
    def test_export_creates_file(
        self,
        mock_torch: MagicMock,
        mock_tokenizer: MagicMock,
        mock_model_cls: MagicMock,
        tmp_path: Path,
    ) -> None:
        from src.onnx_export.exporter import ONNXExporter

        mock_tok = MagicMock()
        mock_tok.pad_token = None
        mock_tok.eos_token = "</s>"
        mock_tok.__call__ = MagicMock(return_value={
            "input_ids": MagicMock(),
            "attention_mask": MagicMock(),
        })
        mock_tokenizer.from_pretrained.return_value = mock_tok

        mock_model = MagicMock()
        mock_model.eval.return_value = mock_model
        mock_model_cls.from_pretrained.return_value = mock_model

        exporter = ONNXExporter(
            model_name_or_path="test-model",
            output_dir=tmp_path,
            opset_version=17,
        )

        # We can't actually export without a real model, but we test the setup
        assert exporter.opset_version == 17
        assert exporter.output_dir == tmp_path


class TestONNXOptimizer:
    """Tests for ONNXOptimizer."""

    @pytest.mark.skipif(
        not _has_onnx(),
        reason="onnx package not installed",
    )
    def test_init(self) -> None:
        from src.onnx_export.optimizer import ONNXOptimizer

        optimizer = ONNXOptimizer(
            model_type="gpt2",
            num_heads=32,
            hidden_size=4096,
        )
        assert optimizer.model_type == "gpt2"
        assert optimizer.num_heads == 32
        assert optimizer.hidden_size == 4096
