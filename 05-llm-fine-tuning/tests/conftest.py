"""Shared test fixtures for the LLM Fine-Tuning Pipeline."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Dict
from unittest.mock import MagicMock, patch

import pytest

from src.config.settings import (
    DataConfig,
    EvalConfig,
    LoRAConfig,
    ModelConfig,
    PipelineSettings,
    TrainingConfig,
    TrainingStrategy,
)


@pytest.fixture
def tmp_dir():
    """Create a temporary directory for test outputs."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield tmpdir


@pytest.fixture
def sample_settings() -> PipelineSettings:
    """Create sample pipeline settings for testing."""
    return PipelineSettings(
        model=ModelConfig(
            name_or_path="gpt2",
            torch_dtype="float32",
            attn_implementation=None,
            quantization="none",
            device_map="cpu",
            gradient_checkpointing=False,
        ),
        lora=LoRAConfig(
            r=8,
            lora_alpha=16,
            lora_dropout=0.05,
            target_modules=["c_attn"],
        ),
        training=TrainingConfig(
            strategy=TrainingStrategy.LORA,
            output_dir="./test_outputs",
            num_train_epochs=1.0,
            per_device_train_batch_size=2,
            per_device_eval_batch_size=2,
            gradient_accumulation_steps=1,
            learning_rate=2e-4,
            max_seq_length=128,
            logging_steps=1,
            eval_steps=5,
            save_steps=10,
            report_to=[],
            bf16=False,
            fp16=False,
            tf32=False,
        ),
        data=DataConfig(
            dataset_name="tatsu-lab/alpaca",
            format="alpaca",
            max_samples=10,
            val_split_ratio=0.2,
            test_split_ratio=0.0,
        ),
        eval=EvalConfig(
            metrics=["perplexity"],
            benchmarks=[],
            safety_eval=False,
        ),
    )


@pytest.fixture
def sample_yaml_config(tmp_dir) -> str:
    """Create a sample YAML config file."""
    config = {
        "model": {
            "name_or_path": "gpt2",
            "torch_dtype": "float32",
            "quantization": "none",
            "device_map": "cpu",
            "gradient_checkpointing": False,
        },
        "lora": {
            "r": 8,
            "lora_alpha": 16,
            "target_modules": ["c_attn"],
        },
        "training": {
            "strategy": "lora",
            "output_dir": os.path.join(tmp_dir, "outputs"),
            "num_train_epochs": 1,
            "per_device_train_batch_size": 2,
            "max_seq_length": 128,
            "report_to": [],
            "bf16": False,
        },
        "data": {
            "dataset_name": "tatsu-lab/alpaca",
            "format": "alpaca",
            "max_samples": 10,
        },
    }

    import yaml

    config_path = os.path.join(tmp_dir, "test_config.yaml")
    with open(config_path, "w") as f:
        yaml.dump(config, f)

    return config_path


@pytest.fixture
def sample_dataset():
    """Create a small sample dataset for testing."""
    from datasets import Dataset

    data = [
        {
            "instruction": "What is machine learning?",
            "input": "",
            "output": "Machine learning is a subset of artificial intelligence.",
        },
        {
            "instruction": "Explain deep learning.",
            "input": "",
            "output": "Deep learning uses neural networks with many layers.",
        },
        {
            "instruction": "Summarize the text.",
            "input": "AI is transforming industries worldwide.",
            "output": "AI transforms industries.",
        },
        {
            "instruction": "Translate to French.",
            "input": "Hello, how are you?",
            "output": "Bonjour, comment allez-vous?",
        },
        {
            "instruction": "Write a poem about nature.",
            "input": "",
            "output": "The trees stand tall, the rivers flow, nature's beauty in full show.",
        },
    ]
    return Dataset.from_list(data)


@pytest.fixture
def sample_formatted_dataset():
    """Create a formatted dataset with 'text' column."""
    from datasets import Dataset

    data = [
        {"text": "Below is an instruction.\n### Instruction:\nWhat is AI?\n### Response:\nAI is artificial intelligence."},
        {"text": "Below is an instruction.\n### Instruction:\nExplain ML.\n### Response:\nML is machine learning."},
        {"text": "Below is an instruction.\n### Instruction:\nWhat is DL?\n### Response:\nDL is deep learning."},
        {"text": "Below is an instruction.\n### Instruction:\nDescribe NLP.\n### Response:\nNLP processes language."},
    ]
    return Dataset.from_list(data)


@pytest.fixture
def sample_dpo_dataset():
    """Create a sample DPO preference dataset."""
    from datasets import Dataset

    data = [
        {
            "prompt": "What is the capital of France?",
            "chosen": "The capital of France is Paris.",
            "rejected": "France is a country in Europe.",
        },
        {
            "prompt": "How do computers work?",
            "chosen": "Computers process binary data using CPUs.",
            "rejected": "Computers are electronic devices.",
        },
    ]
    return Dataset.from_list(data)


@pytest.fixture
def mock_model():
    """Create a mock model for testing."""
    model = MagicMock()
    model.parameters.return_value = [MagicMock(numel=lambda: 1000, requires_grad=True)]
    model.config = MagicMock()
    model.config.model_type = "gpt2"
    model.config.hidden_size = 768
    model.config.num_hidden_layers = 12
    model.config.vocab_size = 50257
    model.device = "cpu"
    return model


@pytest.fixture
def mock_tokenizer():
    """Create a mock tokenizer for testing."""
    tokenizer = MagicMock()
    tokenizer.vocab_size = 50257
    tokenizer.pad_token = "<pad>"
    tokenizer.pad_token_id = 0
    tokenizer.eos_token = "</s>"
    tokenizer.eos_token_id = 2
    tokenizer.encode.return_value = [1, 2, 3, 4, 5]
    tokenizer.decode.return_value = "Test output"
    return tokenizer


@pytest.fixture
def sample_jsonl_file(tmp_dir):
    """Create a sample JSONL file."""
    data = [
        {"instruction": f"Task {i}", "input": "", "output": f"Result {i}"}
        for i in range(20)
    ]
    path = os.path.join(tmp_dir, "data.jsonl")
    with open(path, "w") as f:
        for item in data:
            f.write(json.dumps(item) + "\n")
    return path
