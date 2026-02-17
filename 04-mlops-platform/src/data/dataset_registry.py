"""
Dataset versioning and registry.
"""
from __future__ import annotations

import hashlib
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, Field

from src.config.logging_config import get_logger

logger = get_logger(__name__)


class DatasetVersion(BaseModel):
    """A versioned dataset entry."""
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    name: str
    version: str
    description: str = ""
    path: str = ""
    format: str = "parquet"  # parquet, csv, json, tfrecord
    num_rows: int = 0
    num_columns: int = 0
    size_bytes: int = 0
    hash: str = ""
    schema: dict[str, str] = Field(default_factory=dict)  # column_name -> dtype
    statistics: dict[str, Any] = Field(default_factory=dict)
    tags: dict[str, str] = Field(default_factory=dict)
    splits: dict[str, str] = Field(default_factory=dict)  # split_name -> path
    created_at: datetime = Field(default_factory=datetime.utcnow)
    created_by: Optional[str] = None
    parent_version: Optional[str] = None
    lineage: dict[str, Any] = Field(default_factory=dict)


class DatasetRegistry:
    """
    Registry for versioned datasets.
    Tracks metadata, schema, statistics, and lineage.
    """

    def __init__(self, storage_path: str = "./data_registry"):
        self._storage_path = Path(storage_path)
        self._storage_path.mkdir(parents=True, exist_ok=True)
        self._datasets: dict[str, dict[str, DatasetVersion]] = {}  # name -> {version -> DatasetVersion}
        logger.info("Dataset registry initialized", storage_path=storage_path)

    def register(
        self,
        name: str,
        version: str,
        path: str,
        format: str = "parquet",
        description: str = "",
        schema: dict[str, str] | None = None,
        statistics: dict[str, Any] | None = None,
        tags: dict[str, str] | None = None,
        splits: dict[str, str] | None = None,
        created_by: str | None = None,
        parent_version: str | None = None,
    ) -> DatasetVersion:
        """Register a new dataset version."""
        # Compute file hash and size
        file_path = Path(path)
        file_hash = ""
        size_bytes = 0
        if file_path.exists():
            size_bytes = file_path.stat().st_size
            file_hash = self._compute_hash(path)

        # Infer basic info
        num_rows = 0
        num_columns = 0
        if schema:
            num_columns = len(schema)

        dataset = DatasetVersion(
            name=name,
            version=version,
            description=description,
            path=path,
            format=format,
            num_rows=num_rows,
            num_columns=num_columns,
            size_bytes=size_bytes,
            hash=file_hash,
            schema=schema or {},
            statistics=statistics or {},
            tags=tags or {},
            splits=splits or {},
            created_by=created_by,
            parent_version=parent_version,
        )

        if name not in self._datasets:
            self._datasets[name] = {}

        if version in self._datasets[name]:
            raise ValueError(f"Dataset {name} version {version} already exists")

        self._datasets[name][version] = dataset
        logger.info("Registered dataset", name=name, version=version, size_bytes=size_bytes)
        return dataset

    def get(self, name: str, version: str) -> Optional[DatasetVersion]:
        return self._datasets.get(name, {}).get(version)

    def get_latest(self, name: str) -> Optional[DatasetVersion]:
        versions = self._datasets.get(name, {})
        if not versions:
            return None
        sorted_versions = sorted(versions.values(), key=lambda d: d.created_at, reverse=True)
        return sorted_versions[0]

    def list_datasets(self, tags: dict[str, str] | None = None) -> list[str]:
        """List all dataset names, optionally filtered by tags."""
        if not tags:
            return sorted(self._datasets.keys())
        result: list[str] = []
        for name, versions in self._datasets.items():
            for v in versions.values():
                if all(v.tags.get(k) == val for k, val in tags.items()):
                    result.append(name)
                    break
        return sorted(result)

    def list_versions(self, name: str) -> list[DatasetVersion]:
        versions = self._datasets.get(name, {})
        return sorted(versions.values(), key=lambda d: d.created_at, reverse=True)

    def delete(self, name: str, version: str) -> bool:
        if name in self._datasets and version in self._datasets[name]:
            del self._datasets[name][version]
            if not self._datasets[name]:
                del self._datasets[name]
            return True
        return False

    def compare_versions(self, name: str, version_a: str, version_b: str) -> dict[str, Any]:
        """Compare two versions of a dataset."""
        a = self.get(name, version_a)
        b = self.get(name, version_b)
        if not a or not b:
            return {"error": "Version not found"}

        schema_diff: dict[str, Any] = {
            "added_columns": [c for c in b.schema if c not in a.schema],
            "removed_columns": [c for c in a.schema if c not in b.schema],
            "type_changes": {
                c: {"from": a.schema[c], "to": b.schema[c]}
                for c in set(a.schema) & set(b.schema)
                if a.schema[c] != b.schema[c]
            },
        }

        return {
            "version_a": version_a,
            "version_b": version_b,
            "size_diff_bytes": b.size_bytes - a.size_bytes,
            "row_diff": b.num_rows - a.num_rows,
            "schema_diff": schema_diff,
            "hash_changed": a.hash != b.hash,
        }

    def update_statistics(self, name: str, version: str, statistics: dict[str, Any], num_rows: int = 0) -> Optional[DatasetVersion]:
        """Update statistics for a dataset version."""
        ds = self.get(name, version)
        if ds:
            ds.statistics = statistics
            if num_rows > 0:
                ds.num_rows = num_rows
        return ds

    @staticmethod
    def _compute_hash(file_path: str) -> str:
        h = hashlib.sha256()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                h.update(chunk)
        return h.hexdigest()
