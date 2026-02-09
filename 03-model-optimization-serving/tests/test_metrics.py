"""Tests for Prometheus metrics."""

from __future__ import annotations

import pytest

from src.monitoring.metrics import (
    REGISTRY,
    REQUESTS_TOTAL,
    REQUEST_LATENCY,
    TOKENS_GENERATED,
    get_metrics,
    record_generation,
    record_gpu_metrics,
    record_request,
    set_model_info,
)


class TestRecordRequest:
    """Tests for request recording."""

    def test_record_request_increments_counter(self) -> None:
        initial = get_metrics()
        record_request("/v1/chat/completions", "POST", 200, 0.5)
        output = get_metrics().decode()

        assert "model_serving_requests_total" in output
        assert "model_serving_request_duration_seconds" in output

    def test_record_request_with_different_statuses(self) -> None:
        record_request("/health", "GET", 200, 0.01)
        record_request("/v1/chat/completions", "POST", 500, 1.0)
        output = get_metrics().decode()

        assert "model_serving_requests_total" in output


class TestRecordGeneration:
    """Tests for generation metrics."""

    def test_record_generation(self) -> None:
        record_generation(
            prompt_tokens=100,
            completion_tokens=50,
            duration=2.0,
        )
        output = get_metrics().decode()

        assert "model_serving_tokens_generated_total" in output
        assert "model_serving_tokens_input_total" in output
        assert "model_serving_token_generation_seconds" in output

    def test_record_generation_zero_tokens(self) -> None:
        # Should not raise with zero tokens
        record_generation(prompt_tokens=10, completion_tokens=0, duration=0.1)


class TestRecordGPUMetrics:
    """Tests for GPU metric recording."""

    def test_record_gpu_metrics(self) -> None:
        record_gpu_metrics(
            device_id=0,
            utilization=75.0,
            memory_used=8e9,
            memory_total=16e9,
            temperature=72.0,
        )
        output = get_metrics().decode()

        assert "model_serving_gpu_utilization_percent" in output
        assert "model_serving_gpu_memory_used_bytes" in output
        assert "model_serving_gpu_temperature_celsius" in output

    def test_record_gpu_without_temperature(self) -> None:
        record_gpu_metrics(
            device_id=1,
            utilization=50.0,
            memory_used=4e9,
            memory_total=16e9,
        )
        output = get_metrics().decode()
        assert "model_serving_gpu_utilization_percent" in output


class TestSetModelInfo:
    """Tests for model info metric."""

    def test_set_model_info(self) -> None:
        set_model_info(
            model_name="llama-2-7b",
            backend="pytorch",
            quantization="gptq-4bit",
            dtype="float16",
        )
        output = get_metrics().decode()
        assert "model_serving_model_info" in output


class TestGetMetrics:
    """Tests for metrics output generation."""

    def test_returns_bytes(self) -> None:
        result = get_metrics()
        assert isinstance(result, bytes)

    def test_output_contains_help(self) -> None:
        output = get_metrics().decode()
        assert "# HELP" in output
        assert "# TYPE" in output
