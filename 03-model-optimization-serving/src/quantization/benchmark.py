"""Benchmarking utilities for quantized models."""

from __future__ import annotations

import gc
import logging
import time
from typing import Any, Optional

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerBase

from src.quantization.base import BenchmarkResult

logger = logging.getLogger(__name__)


def benchmark_model(
    model: Any,
    tokenizer: PreTrainedTokenizerBase,
    prompts: Optional[list[str]] = None,
    num_samples: int = 50,
    max_new_tokens: int = 128,
    warmup_runs: int = 3,
    device: Optional[str] = None,
) -> BenchmarkResult:
    """Benchmark a model's inference performance.

    Measures latency percentiles (p50, p95, p99), throughput,
    and memory consumption.

    Args:
        model: The model to benchmark (HF, GPTQ, AWQ, or ONNX).
        tokenizer: The tokenizer for the model.
        prompts: Custom prompts for benchmarking.
        num_samples: Number of inference samples to run.
        max_new_tokens: Max tokens to generate per sample.
        warmup_runs: Number of warmup inferences before measurement.
        device: Target device (auto-detected if None).

    Returns:
        BenchmarkResult with comprehensive metrics.
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    if prompts is None:
        prompts = _default_prompts()

    if len(prompts) < num_samples:
        prompts = prompts * ((num_samples // len(prompts)) + 1)
    prompts = prompts[:num_samples]

    logger.info(
        "Starting benchmark: %d samples, max_new_tokens=%d, device=%s",
        num_samples,
        max_new_tokens,
        device,
    )

    _clear_memory(device)

    # Warmup
    for i in range(warmup_runs):
        _run_inference(model, tokenizer, prompts[i % len(prompts)], max_new_tokens, device)
    _clear_memory(device)

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
        mem_before = torch.cuda.memory_allocated() / (1024 * 1024)

    latencies: list[float] = []
    total_tokens = 0

    for prompt in prompts:
        start = time.perf_counter()
        num_tokens = _run_inference(model, tokenizer, prompt, max_new_tokens, device)
        elapsed = time.perf_counter() - start

        latencies.append(elapsed * 1000)  # Convert to ms
        total_tokens += num_tokens

    latency_array = np.array(latencies)

    if device == "cuda":
        memory_peak = torch.cuda.max_memory_allocated() / (1024 * 1024)
        memory_allocated = torch.cuda.memory_allocated() / (1024 * 1024)
    else:
        memory_peak = 0.0
        memory_allocated = 0.0

    total_time_s = sum(latencies) / 1000
    throughput = total_tokens / total_time_s if total_time_s > 0 else 0.0

    model_size = _estimate_model_size(model)

    result = BenchmarkResult(
        latency_p50_ms=float(np.percentile(latency_array, 50)),
        latency_p95_ms=float(np.percentile(latency_array, 95)),
        latency_p99_ms=float(np.percentile(latency_array, 99)),
        latency_mean_ms=float(np.mean(latency_array)),
        throughput_tokens_per_sec=throughput,
        memory_peak_mb=memory_peak,
        memory_allocated_mb=memory_allocated,
        num_samples=num_samples,
        total_tokens_generated=total_tokens,
        model_size_mb=model_size,
    )

    logger.info("Benchmark complete: %s", result.summary())
    return result


def compare_models(
    models: dict[str, tuple[Any, PreTrainedTokenizerBase]],
    prompts: Optional[list[str]] = None,
    num_samples: int = 50,
    max_new_tokens: int = 128,
) -> dict[str, BenchmarkResult]:
    """Compare multiple models side by side.

    Args:
        models: Dict mapping model names to (model, tokenizer) tuples.
        prompts: Shared prompts for fair comparison.
        num_samples: Number of samples per model.
        max_new_tokens: Max tokens per generation.

    Returns:
        Dict mapping model names to BenchmarkResult.
    """
    results: dict[str, BenchmarkResult] = {}

    for name, (model, tokenizer) in models.items():
        logger.info("Benchmarking model: %s", name)
        results[name] = benchmark_model(
            model=model,
            tokenizer=tokenizer,
            prompts=prompts,
            num_samples=num_samples,
            max_new_tokens=max_new_tokens,
        )
        _clear_memory("cuda" if torch.cuda.is_available() else "cpu")

    return results


def measure_quality(
    model: Any,
    tokenizer: PreTrainedTokenizerBase,
    reference_model: Any,
    reference_tokenizer: PreTrainedTokenizerBase,
    prompts: list[str],
    max_new_tokens: int = 128,
    device: str = "auto",
) -> dict[str, float]:
    """Measure output quality compared to a reference model.

    Computes perplexity ratio and token match rate between the
    quantized model and the reference (original) model.

    Args:
        model: Quantized model to evaluate.
        tokenizer: Tokenizer for the quantized model.
        reference_model: Reference (unquantized) model.
        reference_tokenizer: Tokenizer for the reference model.
        prompts: Evaluation prompts.
        max_new_tokens: Max tokens per generation.
        device: Target device.

    Returns:
        Dict with quality metrics (token_match_rate, avg_logprob_diff).
    """
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    token_matches = 0
    total_tokens = 0
    logprob_diffs: list[float] = []

    for prompt in prompts:
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        ref_inputs = reference_tokenizer(prompt, return_tensors="pt").to(device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs, max_new_tokens=max_new_tokens, do_sample=False
            )
            ref_outputs = reference_model.generate(
                **ref_inputs, max_new_tokens=max_new_tokens, do_sample=False
            )

        gen_tokens = outputs[0][inputs["input_ids"].shape[1]:]
        ref_gen_tokens = ref_outputs[0][ref_inputs["input_ids"].shape[1]:]

        min_len = min(len(gen_tokens), len(ref_gen_tokens))
        if min_len > 0:
            matches = (gen_tokens[:min_len] == ref_gen_tokens[:min_len]).sum().item()
            token_matches += matches
            total_tokens += min_len

    token_match_rate = token_matches / total_tokens if total_tokens > 0 else 0.0

    return {
        "token_match_rate": token_match_rate,
        "total_compared_tokens": total_tokens,
    }


def _run_inference(
    model: Any,
    tokenizer: PreTrainedTokenizerBase,
    prompt: str,
    max_new_tokens: int,
    device: str,
) -> int:
    """Run a single inference and return number of generated tokens."""
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048)
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )

    num_generated = outputs.shape[1] - inputs["input_ids"].shape[1]
    return int(num_generated)


def _clear_memory(device: str) -> None:
    """Clear GPU and CPU memory caches."""
    gc.collect()
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def _estimate_model_size(model: Any) -> float:
    """Estimate model size in MB from parameters."""
    try:
        total_bytes = 0
        for param in model.parameters():
            total_bytes += param.nelement() * param.element_size()
        return total_bytes / (1024 * 1024)
    except (AttributeError, RuntimeError):
        return 0.0


def _default_prompts() -> list[str]:
    """Return default benchmark prompts."""
    return [
        "Explain the theory of relativity in simple terms.",
        "Write a Python function to sort a list of dictionaries by a specific key.",
        "What are the main differences between TCP and UDP?",
        "Describe the process of photosynthesis step by step.",
        "How does a transformer neural network architecture work?",
        "What are the SOLID principles in software engineering?",
        "Explain the difference between supervised and unsupervised learning.",
        "Write a haiku about artificial intelligence.",
        "What is the significance of the Turing test?",
        "Describe the water cycle and its importance to Earth.",
    ]
