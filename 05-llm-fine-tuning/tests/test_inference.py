"""Tests for inference components."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
import torch

from src.inference.generator import GenerationResult, SamplingParams, TextGenerator


class TestSamplingParams:
    def test_defaults(self):
        params = SamplingParams()
        assert params.max_new_tokens == 256
        assert params.temperature == 0.7
        assert params.do_sample is True

    def test_to_generate_kwargs(self):
        params = SamplingParams(
            max_new_tokens=100,
            temperature=0.5,
            top_p=0.8,
            do_sample=True,
        )
        kwargs = params.to_generate_kwargs()
        assert kwargs["max_new_tokens"] == 100
        assert kwargs["temperature"] == 0.5
        assert kwargs["top_p"] == 0.8

    def test_greedy_decoding(self):
        params = SamplingParams(do_sample=False)
        kwargs = params.to_generate_kwargs()
        assert kwargs["temperature"] == 1.0
        assert kwargs["do_sample"] is False

    def test_stop_strings(self):
        params = SamplingParams(stop_strings=["###", "\n\n"])
        assert len(params.stop_strings) == 2


class TestGenerationResult:
    def test_basic_result(self):
        result = GenerationResult(
            text="Generated text",
            prompt="Input prompt",
            num_tokens_generated=10,
            num_tokens_prompt=5,
            generation_time_seconds=0.5,
            tokens_per_second=20.0,
        )
        assert result.text == "Generated text"
        assert result.tokens_per_second == 20.0


class TestTextGenerator:
    def test_initialization(self):
        gen = TextGenerator(device="cpu")
        assert gen.device == "cpu"
        assert gen.default_params is not None

    def test_custom_default_params(self):
        params = SamplingParams(max_new_tokens=100)
        gen = TextGenerator(default_params=params, device="cpu")
        assert gen.default_params.max_new_tokens == 100
