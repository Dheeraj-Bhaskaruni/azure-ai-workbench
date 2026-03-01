"""Tests for data loading, formatting, splitting, analysis, and augmentation."""

from __future__ import annotations

import json
import os
import tempfile

import pytest
from datasets import Dataset

from src.data.analyzer import DatasetAnalyzer, compute_optimal_max_length
from src.data.augmenter import (
    ContextPerturbationAugmenter,
    ParaphraseAugmenter,
    create_augmentation_pipeline,
)
from src.data.formatter import (
    AlpacaFormatter,
    ChatMLFormatter,
    DPOFormatter,
    LlamaFormatter,
    get_formatter,
)
from src.data.splitter import DatasetSplitter, deterministic_split, split_by_length_bins


class TestAlpacaFormatter:
    def test_format_with_input(self, sample_dataset):
        formatter = AlpacaFormatter()
        result = formatter.format_example(sample_dataset[2])
        assert "### Instruction:" in result["text"]
        assert "### Input:" in result["text"]
        assert "### Response:" in result["text"]

    def test_format_without_input(self, sample_dataset):
        formatter = AlpacaFormatter()
        result = formatter.format_example(sample_dataset[0])
        assert "### Instruction:" in result["text"]
        assert "### Input:" not in result["text"]
        assert "### Response:" in result["text"]

    def test_format_dataset(self, sample_dataset):
        formatter = AlpacaFormatter()
        formatted = formatter.format_dataset(sample_dataset, num_proc=1)
        assert "text" in formatted.column_names
        assert len(formatted) == len(sample_dataset)


class TestChatMLFormatter:
    def test_format_basic(self, sample_dataset):
        formatter = ChatMLFormatter()
        result = formatter.format_example(sample_dataset[0])
        assert "<|im_start|>system" in result["text"]
        assert "<|im_start|>user" in result["text"]
        assert "<|im_start|>assistant" in result["text"]
        assert "<|im_end|>" in result["text"]

    def test_custom_system_prompt(self, sample_dataset):
        formatter = ChatMLFormatter(system_prompt="Custom system prompt")
        result = formatter.format_example(sample_dataset[0])
        assert "Custom system prompt" in result["text"]

    def test_multiturn(self):
        formatter = ChatMLFormatter()
        messages = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there"},
            {"role": "user", "content": "How are you?"},
        ]
        result = formatter.format_multiturn(messages)
        assert result.count("<|im_start|>") == 4  # system + 3 messages


class TestLlamaFormatter:
    def test_format_basic(self, sample_dataset):
        formatter = LlamaFormatter()
        result = formatter.format_example(sample_dataset[0])
        assert "[INST]" in result["text"]
        assert "[/INST]" in result["text"]
        assert "<<SYS>>" in result["text"]


class TestDPOFormatter:
    def test_format_basic(self, sample_dpo_dataset):
        formatter = DPOFormatter()
        result = formatter.format_example(sample_dpo_dataset[0])
        assert "prompt" in result
        assert "chosen" in result
        assert "rejected" in result


class TestGetFormatter:
    def test_factory(self):
        for name in ["alpaca", "chatml", "llama", "dpo"]:
            formatter = get_formatter(name)
            assert formatter is not None

    def test_invalid_format(self):
        with pytest.raises(ValueError, match="Unknown format"):
            get_formatter("nonexistent")


class TestDatasetSplitter:
    def test_basic_split(self, sample_dataset):
        splitter = DatasetSplitter(val_ratio=0.2, test_ratio=0.0, seed=42)
        splits = splitter.split(sample_dataset)
        assert "train" in splits
        assert "validation" in splits
        assert len(splits["train"]) + len(splits["validation"]) == len(sample_dataset)

    def test_three_way_split(self):
        ds = Dataset.from_list([{"text": f"example {i}"} for i in range(100)])
        splitter = DatasetSplitter(val_ratio=0.1, test_ratio=0.1, seed=42)
        splits = splitter.split(ds)
        assert "train" in splits
        assert "validation" in splits
        assert "test" in splits
        total = len(splits["train"]) + len(splits["validation"]) + len(splits["test"])
        assert total == 100

    def test_stratified_split(self):
        ds = Dataset.from_list(
            [{"text": f"ex {i}", "category": "A" if i < 50 else "B"} for i in range(100)]
        )
        splitter = DatasetSplitter(
            val_ratio=0.2, test_ratio=0.1, seed=42, stratify_column="category"
        )
        splits = splitter.split(ds)
        assert "train" in splits
        assert len(splits["train"]) > 0

    def test_invalid_ratios(self):
        with pytest.raises(ValueError, match="< 1.0"):
            DatasetSplitter(val_ratio=0.6, test_ratio=0.5)


class TestDeterministicSplit:
    def test_reproducibility(self):
        ds = Dataset.from_list([{"instruction": f"task {i}"} for i in range(50)])
        split1 = deterministic_split(ds, val_ratio=0.2, test_ratio=0.1)
        split2 = deterministic_split(ds, val_ratio=0.2, test_ratio=0.1)
        assert len(split1["train"]) == len(split2["train"])
        assert len(split1["validation"]) == len(split2["validation"])


class TestDatasetAnalyzer:
    def test_basic_analysis(self, sample_formatted_dataset):
        analyzer = DatasetAnalyzer(text_column="text")
        stats = analyzer.analyze(sample_formatted_dataset)
        assert stats.num_examples == 4
        assert stats.avg_tokens > 0
        assert stats.vocab_size > 0

    def test_to_dict(self, sample_formatted_dataset):
        analyzer = DatasetAnalyzer(text_column="text")
        stats = analyzer.analyze(sample_formatted_dataset)
        d = stats.to_dict()
        assert "num_examples" in d
        assert "avg_tokens" in d
        assert "vocab_size" in d


class TestAugmenters:
    def test_paraphrase_rule_based(self, sample_dataset):
        augmenter = ParaphraseAugmenter(target_columns=["instruction"])
        results = augmenter.augment(sample_dataset[0])
        assert len(results) == 1
        assert "_augmentation" in results[0]

    def test_context_perturbation(self, sample_dataset):
        augmenter = ContextPerturbationAugmenter(
            perturbation_types=["add_noise", "add_prefix"]
        )
        results = augmenter.augment(sample_dataset[0])
        assert len(results) == 2

    def test_augment_dataset(self, sample_dataset):
        augmenter = ParaphraseAugmenter(target_columns=["instruction"])
        augmented = augmenter.augment_dataset(
            sample_dataset, num_augmentations=1, keep_original=True
        )
        assert len(augmented) >= len(sample_dataset)

    def test_augmentation_pipeline(self, sample_dataset):
        pipeline = create_augmentation_pipeline(
            [ParaphraseAugmenter(target_columns=["instruction"])],
            num_augmentations_per_step=1,
            keep_original=True,
        )
        result = pipeline(sample_dataset)
        assert len(result) >= len(sample_dataset)
