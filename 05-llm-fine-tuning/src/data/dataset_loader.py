"""Dataset loading from multiple sources: HuggingFace Hub, JSONL, CSV, Parquet.

Handles streaming, sampling, deduplication, and length filtering.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from datasets import Dataset, DatasetDict, load_dataset

from src.config.logging_config import get_logger
from src.config.settings import DataConfig

logger = get_logger(__name__)


class DatasetLoader:
    """Unified dataset loader supporting multiple formats and sources."""

    SUPPORTED_EXTENSIONS = {
        ".jsonl": "json",
        ".json": "json",
        ".csv": "csv",
        ".parquet": "parquet",
        ".tsv": "csv",
        ".arrow": "arrow",
    }

    def __init__(self, config: DataConfig):
        self.config = config

    def load(self) -> DatasetDict:
        """Load dataset from configured source and apply preprocessing.

        Returns:
            DatasetDict with train/validation/test splits.
        """
        if self.config.dataset_name:
            dataset = self._load_from_hub()
        elif self.config.dataset_path:
            dataset = self._load_from_local()
        else:
            raise ValueError("No dataset source configured")

        dataset = self._preprocess(dataset)
        logger.info(
            "dataset_loaded",
            num_train=len(dataset.get("train", [])),
            num_val=len(dataset.get("validation", [])),
            num_test=len(dataset.get("test", [])),
        )
        return dataset

    def _load_from_hub(self) -> DatasetDict:
        """Load dataset from HuggingFace Hub."""
        logger.info("loading_from_hub", dataset=self.config.dataset_name)

        kwargs: Dict[str, Any] = {
            "path": self.config.dataset_name,
            "streaming": self.config.streaming,
        }

        if self.config.dataset_split:
            kwargs["split"] = self.config.dataset_split

        ds = load_dataset(**kwargs)

        if isinstance(ds, Dataset):
            return DatasetDict({"train": ds})
        return ds

    def _load_from_local(self) -> DatasetDict:
        """Load dataset from local file(s)."""
        path = Path(self.config.dataset_path)
        logger.info("loading_from_local", path=str(path))

        if path.is_dir():
            return self._load_from_directory(path)

        ext = path.suffix.lower()
        if ext not in self.SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported file format: {ext}. "
                f"Supported: {list(self.SUPPORTED_EXTENSIONS.keys())}"
            )

        fmt = self.SUPPORTED_EXTENSIONS[ext]
        kwargs: Dict[str, Any] = {"path": fmt, "data_files": str(path)}

        if ext == ".tsv":
            kwargs["delimiter"] = "\t"

        ds = load_dataset(**kwargs)
        if isinstance(ds, DatasetDict) and "train" in ds:
            return ds
        if isinstance(ds, Dataset):
            return DatasetDict({"train": ds})
        # DatasetDict without 'train' key
        first_key = next(iter(ds.keys()))
        return DatasetDict({"train": ds[first_key]})

    def _load_from_directory(self, path: Path) -> DatasetDict:
        """Load from a directory containing split files."""
        splits = {}
        for split_name in ["train", "validation", "test"]:
            for ext, fmt in self.SUPPORTED_EXTENSIONS.items():
                split_file = path / f"{split_name}{ext}"
                if split_file.exists():
                    splits[split_name] = load_dataset(
                        fmt, data_files=str(split_file), split="train"
                    )
                    break

        if not splits:
            # Try loading all files as train
            data_files = [
                str(f) for f in path.iterdir() if f.suffix in self.SUPPORTED_EXTENSIONS
            ]
            if data_files:
                ext = Path(data_files[0]).suffix
                fmt = self.SUPPORTED_EXTENSIONS[ext]
                splits["train"] = load_dataset(
                    fmt, data_files=data_files, split="train"
                )

        if not splits:
            raise ValueError(f"No supported data files found in {path}")

        return DatasetDict(splits)

    def _preprocess(self, dataset: DatasetDict) -> DatasetDict:
        """Apply filtering, sampling, and deduplication."""
        result = {}
        for split_name, ds in dataset.items():
            if self.config.max_samples and len(ds) > self.config.max_samples:
                ds = ds.shuffle(seed=self.config.shuffle_seed).select(
                    range(self.config.max_samples)
                )
                logger.info(
                    "sampled_dataset",
                    split=split_name,
                    n=self.config.max_samples,
                )

            if self.config.filter_min_length > 0 or self.config.filter_max_length:
                ds = self._filter_by_length(ds)

            if self.config.dedup:
                ds = self._deduplicate(ds)

            if self.config.shuffle:
                ds = ds.shuffle(seed=self.config.shuffle_seed)

            result[split_name] = ds

        return DatasetDict(result)

    def _filter_by_length(self, ds: Dataset) -> Dataset:
        """Filter examples by text length."""
        text_col = self.config.text_column

        def length_filter(example: Dict) -> bool:
            text = example.get(text_col, "")
            if not isinstance(text, str):
                text = str(text)
            length = len(text)
            if length < self.config.filter_min_length:
                return False
            if self.config.filter_max_length and length > self.config.filter_max_length:
                return False
            return True

        # Only filter if the text column exists
        if text_col in ds.column_names:
            original_len = len(ds)
            ds = ds.filter(length_filter, num_proc=self.config.preprocessing_num_workers)
            logger.info(
                "length_filtered",
                original=original_len,
                remaining=len(ds),
            )
        return ds

    def _deduplicate(self, ds: Dataset) -> Dataset:
        """Remove duplicate examples based on content hash."""
        seen_hashes = set()
        indices_to_keep = []

        # Use the most informative column available
        columns = ds.column_names
        hash_columns = []
        for col in [
            self.config.output_column,
            self.config.instruction_column,
            self.config.text_column,
        ]:
            if col in columns:
                hash_columns.append(col)
                break

        if not hash_columns:
            hash_columns = [columns[0]]

        for idx, example in enumerate(ds):
            hash_content = "||".join(
                str(example.get(col, "")) for col in hash_columns
            )
            content_hash = hashlib.md5(hash_content.encode()).hexdigest()
            if content_hash not in seen_hashes:
                seen_hashes.add(content_hash)
                indices_to_keep.append(idx)

        original_len = len(ds)
        ds = ds.select(indices_to_keep)
        removed = original_len - len(ds)
        if removed > 0:
            logger.info("deduplicated", removed=removed, remaining=len(ds))
        return ds


def load_multiple_datasets(
    configs: List[DataConfig],
    weights: Optional[List[float]] = None,
) -> Dataset:
    """Load and interleave multiple datasets with optional weighting.

    Args:
        configs: List of DataConfig for each dataset.
        weights: Optional sampling weights for interleaving.

    Returns:
        Single interleaved Dataset.
    """
    from datasets import interleave_datasets

    datasets = []
    for config in configs:
        loader = DatasetLoader(config)
        ds = loader.load()
        datasets.append(ds["train"])

    if weights:
        if len(weights) != len(datasets):
            raise ValueError("Number of weights must match number of datasets")
        return interleave_datasets(datasets, probabilities=weights)

    return interleave_datasets(datasets)
