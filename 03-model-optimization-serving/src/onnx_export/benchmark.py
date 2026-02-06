"""Benchmark ONNX models against PyTorch baselines."""

from __future__ import annotations

import gc
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np
import onnxruntime as ort
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

logger = logging.getLogger(__name__)


@dataclass
class ONNXBenchmarkResult:
    """Benchmark comparison between ONNX and PyTorch."""

    pytorch_latency_ms: float
    onnx_latency_ms: float
    speedup: float
    pytorch_throughput_samples_per_sec: float
    onnx_throughput_samples_per_sec: float
    pytorch_memory_mb: float
    onnx_memory_mb: float
    num_samples: int
    sequence_length: int
    batch_size: int
    latency_details: dict[str, Any] = field(default_factory=dict)

    def summary(self) -> str:
        """Human-readable summary."""
        return (
            f"PyTorch: {self.pytorch_latency_ms:.1f}ms | "
            f"ONNX: {self.onnx_latency_ms:.1f}ms | "
            f"Speedup: {self.speedup:.2f}x | "
            f"PT throughput: {self.pytorch_throughput_samples_per_sec:.1f}/s | "
            f"ONNX throughput: {self.onnx_throughput_samples_per_sec:.1f}/s"
        )


class ONNXBenchmarker:
    """Compare inference performance between ONNX Runtime and PyTorch."""

    def __init__(
        self,
        pytorch_model_path: str,
        onnx_model_path: Path,
        device: str = "cpu",
    ) -> None:
        self.pytorch_model_path = pytorch_model_path
        self.onnx_model_path = Path(onnx_model_path)
        self.device = device

    def benchmark(
        self,
        num_samples: int = 100,
        warmup_runs: int = 10,
        sequence_lengths: Optional[list[int]] = None,
        batch_sizes: Optional[list[int]] = None,
    ) -> list[ONNXBenchmarkResult]:
        """Run benchmarks across multiple configurations.

        Args:
            num_samples: Number of inference iterations per config.
            warmup_runs: Warmup iterations.
            sequence_lengths: List of sequence lengths to test.
            batch_sizes: List of batch sizes to test.

        Returns:
            List of ONNXBenchmarkResult for each (seq_len, batch_size) pair.
        """
        if sequence_lengths is None:
            sequence_lengths = [32, 64, 128, 256, 512]
        if batch_sizes is None:
            batch_sizes = [1, 4, 8]

        tokenizer = AutoTokenizer.from_pretrained(
            self.pytorch_model_path, trust_remote_code=False
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        pytorch_model = AutoModelForCausalLM.from_pretrained(
            self.pytorch_model_path,
            torch_dtype=torch.float32,
            device_map=self.device,
            trust_remote_code=False,
        )
        pytorch_model.eval()

        providers = ["CPUExecutionProvider"]
        if self.device == "cuda":
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]

        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_options.intra_op_num_threads = 4

        ort_session = ort.InferenceSession(
            str(self.onnx_model_path),
            sess_options=sess_options,
            providers=providers,
        )

        results: list[ONNXBenchmarkResult] = []

        for seq_len in sequence_lengths:
            for batch_size in batch_sizes:
                logger.info(
                    "Benchmarking: seq_len=%d, batch_size=%d", seq_len, batch_size
                )

                dummy_inputs = _create_inputs(tokenizer, batch_size, seq_len)

                pt_latencies = _benchmark_pytorch(
                    pytorch_model, dummy_inputs, num_samples, warmup_runs, self.device
                )

                onnx_inputs = {
                    k: v.numpy() for k, v in dummy_inputs.items()
                }
                onnx_latencies = _benchmark_onnx(
                    ort_session, onnx_inputs, num_samples, warmup_runs
                )

                pt_mean = float(np.mean(pt_latencies))
                onnx_mean = float(np.mean(onnx_latencies))
                speedup = pt_mean / onnx_mean if onnx_mean > 0 else 0.0

                result = ONNXBenchmarkResult(
                    pytorch_latency_ms=pt_mean,
                    onnx_latency_ms=onnx_mean,
                    speedup=speedup,
                    pytorch_throughput_samples_per_sec=1000 / pt_mean * batch_size if pt_mean > 0 else 0,
                    onnx_throughput_samples_per_sec=1000 / onnx_mean * batch_size if onnx_mean > 0 else 0,
                    pytorch_memory_mb=0.0,
                    onnx_memory_mb=0.0,
                    num_samples=num_samples,
                    sequence_length=seq_len,
                    batch_size=batch_size,
                    latency_details={
                        "pytorch_p50": float(np.percentile(pt_latencies, 50)),
                        "pytorch_p95": float(np.percentile(pt_latencies, 95)),
                        "pytorch_p99": float(np.percentile(pt_latencies, 99)),
                        "onnx_p50": float(np.percentile(onnx_latencies, 50)),
                        "onnx_p95": float(np.percentile(onnx_latencies, 95)),
                        "onnx_p99": float(np.percentile(onnx_latencies, 99)),
                    },
                )

                results.append(result)
                logger.info("  %s", result.summary())

        del pytorch_model
        gc.collect()

        return results


def _create_inputs(
    tokenizer: Any, batch_size: int, seq_len: int
) -> dict[str, torch.Tensor]:
    """Create dummy input tensors."""
    text = "Benchmark input text for performance testing."
    texts = [text] * batch_size

    encoded = tokenizer(
        texts,
        padding="max_length",
        max_length=seq_len,
        truncation=True,
        return_tensors="pt",
    )
    return {
        "input_ids": encoded["input_ids"],
        "attention_mask": encoded["attention_mask"],
    }


def _benchmark_pytorch(
    model: Any,
    inputs: dict[str, torch.Tensor],
    num_samples: int,
    warmup_runs: int,
    device: str,
) -> list[float]:
    """Benchmark PyTorch model inference.

    Returns:
        List of latencies in milliseconds.
    """
    device_inputs = {k: v.to(device) for k, v in inputs.items()}

    for _ in range(warmup_runs):
        with torch.no_grad():
            model(**device_inputs)

    if device == "cuda":
        torch.cuda.synchronize()

    latencies: list[float] = []
    for _ in range(num_samples):
        if device == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.no_grad():
            model(**device_inputs)
        if device == "cuda":
            torch.cuda.synchronize()
        elapsed = (time.perf_counter() - start) * 1000
        latencies.append(elapsed)

    return latencies


def _benchmark_onnx(
    session: ort.InferenceSession,
    inputs: dict[str, np.ndarray],
    num_samples: int,
    warmup_runs: int,
) -> list[float]:
    """Benchmark ONNX Runtime inference.

    Returns:
        List of latencies in milliseconds.
    """
    for _ in range(warmup_runs):
        session.run(None, inputs)

    latencies: list[float] = []
    for _ in range(num_samples):
        start = time.perf_counter()
        session.run(None, inputs)
        elapsed = (time.perf_counter() - start) * 1000
        latencies.append(elapsed)

    return latencies
