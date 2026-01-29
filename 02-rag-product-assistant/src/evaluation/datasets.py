"""Evaluation dataset loading from JSONL files."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, Field

from src.config.logging_config import get_logger
from src.evaluation.evaluator import EvalSample

logger = get_logger(__name__)


class EvalDatasetEntry(BaseModel):
    """Schema for a single entry in a JSONL evaluation dataset."""

    query: str
    expected_doc_ids: list[str] = Field(default_factory=list)
    expected_answer: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class EvalDataset:
    """Manages evaluation datasets stored as JSONL files."""

    def __init__(self, entries: Optional[list[EvalDatasetEntry]] = None) -> None:
        self.entries: list[EvalDatasetEntry] = entries or []

    @classmethod
    def from_jsonl(cls, path: str | Path) -> EvalDataset:
        """Load a dataset from a JSONL file.

        Each line should be a JSON object matching EvalDatasetEntry.

        Args:
            path: Path to the JSONL file.

        Returns:
            An EvalDataset instance.
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Dataset file not found: {path}")

        entries: list[EvalDatasetEntry] = []
        with open(path, "r", encoding="utf-8") as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                    entries.append(EvalDatasetEntry(**data))
                except (json.JSONDecodeError, ValueError) as e:
                    logger.warning("dataset_parse_error", line=line_num, error=str(e))

        logger.info("dataset_loaded", path=str(path), entries=len(entries))
        return cls(entries=entries)

    @classmethod
    def from_list(cls, data: list[dict[str, Any]]) -> EvalDataset:
        """Create a dataset from a list of dicts.

        Args:
            data: List of dicts matching EvalDatasetEntry schema.

        Returns:
            An EvalDataset instance.
        """
        entries = [EvalDatasetEntry(**d) for d in data]
        return cls(entries=entries)

    def to_eval_samples(self, retrieved_map: Optional[dict[str, list[str]]] = None) -> list[EvalSample]:
        """Convert dataset entries to EvalSample objects.

        Args:
            retrieved_map: Optional mapping from query -> retrieved_doc_ids.
                           If not provided, retrieved_doc_ids will be empty.

        Returns:
            List of EvalSample ready for evaluation.
        """
        samples: list[EvalSample] = []
        for entry in self.entries:
            retrieved = retrieved_map.get(entry.query, []) if retrieved_map else []
            samples.append(
                EvalSample(
                    query=entry.query,
                    expected_doc_ids=entry.expected_doc_ids,
                    retrieved_doc_ids=retrieved,
                    expected_answer=entry.expected_answer,
                )
            )
        return samples

    def to_jsonl(self, path: str | Path) -> None:
        """Save the dataset to a JSONL file.

        Args:
            path: Output file path.
        """
        path = Path(path)
        with open(path, "w", encoding="utf-8") as f:
            for entry in self.entries:
                f.write(entry.model_dump_json() + "\n")
        logger.info("dataset_saved", path=str(path), entries=len(self.entries))

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, index: int) -> EvalDatasetEntry:
        return self.entries[index]
