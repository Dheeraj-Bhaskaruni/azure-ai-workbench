"""Calibration dataset loading from HuggingFace for quantization."""

from __future__ import annotations

import logging
from typing import Any, Optional

from datasets import load_dataset
from transformers import PreTrainedTokenizerBase

logger = logging.getLogger(__name__)

# Default dataset configurations
DATASET_CONFIGS: dict[str, dict[str, Any]] = {
    "wikitext": {
        "path": "wikitext",
        "name": "wikitext-2-raw-v1",
        "split": "train",
        "text_column": "text",
    },
    "c4": {
        "path": "allenai/c4",
        "name": "en",
        "split": "train",
        "text_column": "text",
        "streaming": True,
    },
    "ptb": {
        "path": "ptb_text_only",
        "name": "penn_treebank",
        "split": "train",
        "text_column": "sentence",
    },
    "pile": {
        "path": "monology/pile-uncopyrighted",
        "split": "train",
        "text_column": "text",
        "streaming": True,
    },
}


def load_calibration_dataset(
    dataset_name: str = "wikitext",
    tokenizer: Optional[PreTrainedTokenizerBase] = None,
    num_samples: int = 128,
    seq_len: int = 2048,
    seed: int = 42,
) -> list[str]:
    """Load calibration data from HuggingFace datasets.

    Args:
        dataset_name: Name of the dataset (wikitext, c4, ptb, pile).
        tokenizer: Tokenizer for filtering by sequence length.
        num_samples: Number of calibration samples to return.
        seq_len: Target sequence length for filtering.
        seed: Random seed for reproducibility.

    Returns:
        List of text strings suitable for calibration.
    """
    logger.info(
        "Loading calibration dataset: %s (num_samples=%d, seq_len=%d)",
        dataset_name,
        num_samples,
        seq_len,
    )

    config = DATASET_CONFIGS.get(dataset_name)
    if config is None:
        logger.info(
            "Unknown dataset '%s', attempting to load directly from HuggingFace",
            dataset_name,
        )
        config = {
            "path": dataset_name,
            "split": "train",
            "text_column": "text",
        }

    dataset = _load_raw_dataset(config)
    text_column = config["text_column"]

    texts = _extract_and_filter_texts(
        dataset=dataset,
        text_column=text_column,
        tokenizer=tokenizer,
        num_samples=num_samples * 3,  # Over-sample for filtering
        min_length=64,
    )

    if tokenizer is not None:
        texts = _truncate_to_seq_len(texts, tokenizer, seq_len)

    if len(texts) > num_samples:
        import random
        rng = random.Random(seed)
        rng.shuffle(texts)
        texts = texts[:num_samples]

    if len(texts) < num_samples:
        logger.warning(
            "Only %d calibration samples available (requested %d)",
            len(texts),
            num_samples,
        )

    logger.info("Loaded %d calibration samples", len(texts))
    return texts


def _load_raw_dataset(config: dict[str, Any]) -> Any:
    """Load a dataset from HuggingFace with the given configuration."""
    load_kwargs: dict[str, Any] = {
        "path": config["path"],
        "split": config.get("split", "train"),
    }

    if "name" in config:
        load_kwargs["name"] = config["name"]
    if config.get("streaming", False):
        load_kwargs["streaming"] = True

    return load_dataset(**load_kwargs)


def _extract_and_filter_texts(
    dataset: Any,
    text_column: str,
    tokenizer: Optional[PreTrainedTokenizerBase],
    num_samples: int,
    min_length: int = 64,
) -> list[str]:
    """Extract text samples from a dataset, filtering short entries.

    Args:
        dataset: HuggingFace dataset object.
        text_column: Column name containing text.
        tokenizer: Optional tokenizer for length estimation.
        num_samples: Maximum number of samples to extract.
        min_length: Minimum character length to include.

    Returns:
        Filtered list of text samples.
    """
    texts: list[str] = []
    count = 0

    for sample in dataset:
        if count >= num_samples:
            break

        text = sample.get(text_column, "")
        if not isinstance(text, str) or len(text.strip()) < min_length:
            continue

        texts.append(text.strip())
        count += 1

    return texts


def _truncate_to_seq_len(
    texts: list[str],
    tokenizer: PreTrainedTokenizerBase,
    seq_len: int,
) -> list[str]:
    """Truncate texts to fit within the target sequence length.

    Args:
        texts: Input text samples.
        tokenizer: Tokenizer for encoding.
        seq_len: Maximum sequence length in tokens.

    Returns:
        List of truncated text samples.
    """
    truncated: list[str] = []

    for text in texts:
        encoded = tokenizer(
            text,
            truncation=True,
            max_length=seq_len,
            return_tensors=None,
        )
        decoded = tokenizer.decode(encoded["input_ids"], skip_special_tokens=True)
        if decoded.strip():
            truncated.append(decoded)

    return truncated


def create_calibration_dataloader(
    texts: list[str],
    tokenizer: PreTrainedTokenizerBase,
    batch_size: int = 1,
    seq_len: int = 2048,
) -> Any:
    """Create a DataLoader from calibration texts.

    Args:
        texts: Calibration text samples.
        tokenizer: Tokenizer for encoding.
        batch_size: Batch size for the DataLoader.
        seq_len: Maximum sequence length.

    Returns:
        PyTorch DataLoader with tokenized calibration data.
    """
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    all_input_ids: list[list[int]] = []
    all_attention_masks: list[list[int]] = []

    for text in texts:
        encoded = tokenizer(
            text,
            truncation=True,
            max_length=seq_len,
            padding="max_length",
            return_tensors=None,
        )
        all_input_ids.append(encoded["input_ids"])
        all_attention_masks.append(encoded["attention_mask"])

    input_ids_tensor = torch.tensor(all_input_ids, dtype=torch.long)
    attention_mask_tensor = torch.tensor(all_attention_masks, dtype=torch.long)

    dataset = TensorDataset(input_ids_tensor, attention_mask_tensor)
    return DataLoader(dataset, batch_size=batch_size, shuffle=False)
