"""Dataset splitting utilities with stratification support.

Provides train/validation/test splitting with optional stratification
by category, length bins, or custom criteria.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
from datasets import Dataset, DatasetDict

from src.config.logging_config import get_logger

logger = get_logger(__name__)


class DatasetSplitter:
    """Split datasets into train/validation/test with stratification."""

    def __init__(
        self,
        val_ratio: float = 0.1,
        test_ratio: float = 0.05,
        seed: int = 42,
        stratify_column: Optional[str] = None,
    ):
        """Initialize splitter.

        Args:
            val_ratio: Fraction for validation set.
            test_ratio: Fraction for test set.
            seed: Random seed for reproducibility.
            stratify_column: Column to use for stratified splitting.
        """
        if val_ratio + test_ratio >= 1.0:
            raise ValueError("val_ratio + test_ratio must be < 1.0")

        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.seed = seed
        self.stratify_column = stratify_column

    def split(self, dataset: Dataset) -> DatasetDict:
        """Split a dataset into train/validation/test.

        Args:
            dataset: Input dataset.

        Returns:
            DatasetDict with 'train', 'validation', 'test' splits.
        """
        if self.stratify_column and self.stratify_column in dataset.column_names:
            return self._stratified_split(dataset)
        return self._random_split(dataset)

    def _random_split(self, dataset: Dataset) -> DatasetDict:
        """Perform random train/val/test split."""
        n = len(dataset)
        n_test = max(1, int(n * self.test_ratio)) if self.test_ratio > 0 else 0
        n_val = max(1, int(n * self.val_ratio)) if self.val_ratio > 0 else 0
        n_train = n - n_val - n_test

        if n_train <= 0:
            raise ValueError(
                f"Not enough data ({n}) for the requested split ratios"
            )

        dataset = dataset.shuffle(seed=self.seed)

        splits = {
            "train": dataset.select(range(n_train)),
            "validation": dataset.select(range(n_train, n_train + n_val)),
        }
        if n_test > 0:
            splits["test"] = dataset.select(range(n_train + n_val, n))

        logger.info(
            "random_split",
            train=n_train,
            validation=n_val,
            test=n_test,
        )
        return DatasetDict(splits)

    def _stratified_split(self, dataset: Dataset) -> DatasetDict:
        """Perform stratified split preserving label distribution."""
        rng = np.random.RandomState(self.seed)
        labels = dataset[self.stratify_column]

        # Group indices by label
        label_indices: Dict[Any, List[int]] = {}
        for idx, label in enumerate(labels):
            label_key = str(label) if not isinstance(label, (str, int, float)) else label
            label_indices.setdefault(label_key, []).append(idx)

        train_indices, val_indices, test_indices = [], [], []

        for label, indices in label_indices.items():
            rng.shuffle(indices)
            n = len(indices)
            n_test = max(1, int(n * self.test_ratio)) if self.test_ratio > 0 and n > 2 else 0
            n_val = max(1, int(n * self.val_ratio)) if self.val_ratio > 0 and n > 1 else 0
            n_train = n - n_val - n_test

            if n_train <= 0:
                # Tiny class: put everything in train
                train_indices.extend(indices)
                continue

            train_indices.extend(indices[:n_train])
            val_indices.extend(indices[n_train : n_train + n_val])
            test_indices.extend(indices[n_train + n_val :])

        # Shuffle split indices
        rng.shuffle(train_indices)
        rng.shuffle(val_indices)
        rng.shuffle(test_indices)

        splits = {
            "train": dataset.select(train_indices),
            "validation": dataset.select(val_indices),
        }
        if test_indices:
            splits["test"] = dataset.select(test_indices)

        logger.info(
            "stratified_split",
            column=self.stratify_column,
            train=len(train_indices),
            validation=len(val_indices),
            test=len(test_indices),
            num_strata=len(label_indices),
        )
        return DatasetDict(splits)


def split_by_length_bins(
    dataset: Dataset,
    text_column: str = "text",
    num_bins: int = 5,
    val_ratio: float = 0.1,
    test_ratio: float = 0.05,
    seed: int = 42,
) -> DatasetDict:
    """Split dataset using stratification on text length bins.

    This ensures each split has a similar distribution of sequence lengths.

    Args:
        dataset: Input dataset.
        text_column: Column containing text to measure length.
        num_bins: Number of length bins for stratification.
        val_ratio: Fraction for validation.
        test_ratio: Fraction for test.
        seed: Random seed.

    Returns:
        DatasetDict with stratified splits.
    """
    lengths = [len(str(ex.get(text_column, ""))) for ex in dataset]
    bin_edges = np.percentile(lengths, np.linspace(0, 100, num_bins + 1))

    length_bins = np.digitize(lengths, bin_edges[1:-1])
    dataset = dataset.add_column("_length_bin", length_bins.tolist())

    splitter = DatasetSplitter(
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
        stratify_column="_length_bin",
    )
    result = splitter.split(dataset)

    # Remove temporary column
    return DatasetDict(
        {k: v.remove_columns("_length_bin") for k, v in result.items()}
    )


def deterministic_split(
    dataset: Dataset,
    val_ratio: float = 0.1,
    test_ratio: float = 0.05,
    hash_column: str = "instruction",
) -> DatasetDict:
    """Deterministic split based on content hash (no randomness).

    Useful for ensuring the same example always goes to the same split,
    regardless of data ordering or seed.

    Args:
        dataset: Input dataset.
        val_ratio: Fraction for validation.
        test_ratio: Fraction for test.
        hash_column: Column to hash for split assignment.

    Returns:
        DatasetDict with deterministic splits.
    """
    train_indices, val_indices, test_indices = [], [], []
    val_threshold = int(val_ratio * 100)
    test_threshold = int((val_ratio + test_ratio) * 100)

    for idx, example in enumerate(dataset):
        content = str(example.get(hash_column, str(idx)))
        hash_val = int(hashlib.md5(content.encode()).hexdigest(), 16) % 100

        if hash_val < val_threshold:
            val_indices.append(idx)
        elif hash_val < test_threshold:
            test_indices.append(idx)
        else:
            train_indices.append(idx)

    splits = {
        "train": dataset.select(train_indices),
        "validation": dataset.select(val_indices),
    }
    if test_indices:
        splits["test"] = dataset.select(test_indices)

    logger.info(
        "deterministic_split",
        train=len(train_indices),
        validation=len(val_indices),
        test=len(test_indices),
    )
    return DatasetDict(splits)
