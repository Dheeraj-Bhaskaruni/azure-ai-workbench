"""Tests for quantization module."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.quantization.base import BaseQuantizer, BenchmarkResult, QuantizationResult


def _has_auto_gptq() -> bool:
    """Check if the auto_gptq package is available."""
    try:
        import auto_gptq  # noqa: F401
        return True
    except ImportError:
        return False


class TestBenchmarkResult:
    """Tests for BenchmarkResult dataclass."""

    def test_summary_format(self) -> None:
        result = BenchmarkResult(
            latency_p50_ms=10.0,
            latency_p95_ms=25.0,
            latency_p99_ms=50.0,
            latency_mean_ms=15.0,
            throughput_tokens_per_sec=100.0,
            memory_peak_mb=1000.0,
            memory_allocated_mb=800.0,
            num_samples=50,
            total_tokens_generated=5000,
            model_size_mb=7000.0,
        )
        summary = result.summary()
        assert "p50=10.0ms" in summary
        assert "p95=25.0ms" in summary
        assert "p99=50.0ms" in summary
        assert "100.0 tok/s" in summary
        assert "1000MB peak" in summary
        assert "7000MB" in summary


class TestQuantizationResult:
    """Tests for QuantizationResult dataclass."""

    def test_size_reduction_pct(self) -> None:
        result = QuantizationResult(
            method="gptq",
            bits=4,
            original_size_mb=14000.0,
            quantized_size_mb=3500.0,
            compression_ratio=4.0,
            output_path=Path("/tmp/test"),
            duration_seconds=120.0,
        )
        assert result.size_reduction_pct == pytest.approx(75.0)

    def test_size_reduction_zero_original(self) -> None:
        result = QuantizationResult(
            method="gptq",
            bits=4,
            original_size_mb=0.0,
            quantized_size_mb=0.0,
            compression_ratio=0.0,
            output_path=Path("/tmp/test"),
            duration_seconds=0.0,
        )
        assert result.size_reduction_pct == 0.0


class TestBaseQuantizer:
    """Tests for the BaseQuantizer abstract class."""

    def test_output_dir_creation(self, tmp_path: Path) -> None:
        output_dir = tmp_path / "new_dir" / "nested"

        class ConcreteQuantizer(BaseQuantizer):
            def quantize(self, calibration_data=None, **kwargs):
                pass
            def load_quantized(self, path=None):
                pass

        quantizer = ConcreteQuantizer(
            model_name_or_path="test-model",
            output_dir=output_dir,
            bits=4,
        )
        assert output_dir.exists()

    def test_get_model_size_file(self, tmp_path: Path) -> None:
        test_file = tmp_path / "model.bin"
        test_file.write_bytes(b"0" * 1024 * 1024)  # 1 MB

        class ConcreteQuantizer(BaseQuantizer):
            def quantize(self, calibration_data=None, **kwargs):
                pass
            def load_quantized(self, path=None):
                pass

        quantizer = ConcreteQuantizer(
            model_name_or_path="test",
            output_dir=tmp_path,
        )
        size = quantizer._get_model_size_mb(test_file)
        assert size == pytest.approx(1.0, abs=0.1)

    def test_get_model_size_directory(self, tmp_path: Path) -> None:
        model_dir = tmp_path / "model"
        model_dir.mkdir()
        (model_dir / "file1.bin").write_bytes(b"0" * 512 * 1024)
        (model_dir / "file2.bin").write_bytes(b"0" * 512 * 1024)

        class ConcreteQuantizer(BaseQuantizer):
            def quantize(self, calibration_data=None, **kwargs):
                pass
            def load_quantized(self, path=None):
                pass

        quantizer = ConcreteQuantizer(
            model_name_or_path="test",
            output_dir=tmp_path,
        )
        size = quantizer._get_model_size_mb(model_dir)
        assert size == pytest.approx(1.0, abs=0.1)

    def test_timed_context(self, tmp_path: Path) -> None:
        import time

        class ConcreteQuantizer(BaseQuantizer):
            def quantize(self, calibration_data=None, **kwargs):
                pass
            def load_quantized(self, path=None):
                pass

        quantizer = ConcreteQuantizer(
            model_name_or_path="test",
            output_dir=tmp_path,
        )
        with quantizer._timed_context() as timer:
            time.sleep(0.05)

        assert timer.elapsed > 0.04
        assert timer.elapsed < 1.0


class TestGPTQQuantizer:
    """Tests for GPTQ quantizer (mocked)."""

    def test_quantize_creates_output(
        self,
        tmp_path: Path,
    ) -> None:
        # Mock auto_gptq at the sys.modules level so the import inside
        # gptq_quantizer.py succeeds even when auto_gptq is not installed.
        mock_auto_gptq = MagicMock()
        mock_gptq_cls = MagicMock()
        mock_auto_gptq.AutoGPTQForCausalLM = mock_gptq_cls
        mock_auto_gptq.BaseQuantizeConfig = MagicMock()

        # Ensure the module is re-imported with our mocks in place
        modules_to_mock = {
            "auto_gptq": mock_auto_gptq,
        }
        saved_modules = {k: sys.modules.get(k) for k in modules_to_mock}
        # Also remove previously cached gptq_quantizer module so it reimports
        gptq_mod_key = "src.quantization.gptq_quantizer"
        saved_gptq_mod = sys.modules.pop(gptq_mod_key, None)

        try:
            sys.modules.update(modules_to_mock)

            # Now we can safely import (or reimport) the module
            if gptq_mod_key in sys.modules:
                importlib.reload(sys.modules[gptq_mod_key])
            from src.quantization.gptq_quantizer import GPTQQuantizer

            with patch("src.quantization.gptq_quantizer.AutoTokenizer") as mock_tokenizer, \
                 patch("src.quantization.gptq_quantizer.load_calibration_dataset") as mock_calib:

                mock_calib.return_value = ["sample text"] * 4
                mock_tok_inst = MagicMock()
                mock_tok_inst.pad_token = None
                mock_tok_inst.eos_token = "</s>"
                mock_tok_inst.__call__ = MagicMock(return_value={
                    "input_ids": MagicMock(),
                    "attention_mask": MagicMock(),
                })
                mock_tokenizer.from_pretrained.return_value = mock_tok_inst

                mock_model = MagicMock()
                mock_gptq_cls.from_pretrained.return_value = mock_model

                # Create a fake model dir so original size > 0
                model_dir = tmp_path / "model"
                model_dir.mkdir()
                (model_dir / "model.bin").write_bytes(b"0" * 1000)

                quantizer = GPTQQuantizer(
                    model_name_or_path=str(model_dir),
                    output_dir=tmp_path / "output",
                    bits=4,
                )

                result = quantizer.quantize(calibration_samples=4)

                assert result.method == "gptq"
                assert result.bits == 4
                assert mock_model.quantize.called
                assert mock_model.save_quantized.called
        finally:
            # Restore original sys.modules state
            for k, v in saved_modules.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v
            if saved_gptq_mod is not None:
                sys.modules[gptq_mod_key] = saved_gptq_mod
            else:
                sys.modules.pop(gptq_mod_key, None)
