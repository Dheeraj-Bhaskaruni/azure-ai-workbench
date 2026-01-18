"""Metadata catalog for datasets with statistics and quality metrics."""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from src.config.logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class DatasetMetadata:
    """Metadata for a registered dataset."""

    name: str
    version: str = "1.0.0"
    description: str = ""
    source: str = ""
    schema: dict[str, str] = field(default_factory=dict)
    row_count: int = 0
    size_bytes: int = 0
    quality_scores: dict[str, float] = field(default_factory=dict)
    tags: list[str] = field(default_factory=list)
    created_at: datetime = field(default_factory=datetime.utcnow)
    updated_at: datetime = field(default_factory=datetime.utcnow)
    statistics: dict[str, Any] = field(default_factory=dict)


class MetadataStore:
    """In-memory metadata catalog for datasets (replace with DB for production)."""

    def __init__(self) -> None:
        self._datasets: dict[str, DatasetMetadata] = {}

    def register_dataset(self, metadata: DatasetMetadata) -> None:
        """Register a new dataset or update existing."""
        key = f"{metadata.name}:{metadata.version}"
        self._datasets[key] = metadata
        logger.info("dataset_registered", name=metadata.name, version=metadata.version)

    def get_dataset(self, name: str, version: str | None = None) -> DatasetMetadata | None:
        """Get dataset metadata by name and optionally version."""
        if version:
            return self._datasets.get(f"{name}:{version}")
        # Return latest version
        matches = [(k, v) for k, v in self._datasets.items() if k.startswith(f"{name}:")]
        if not matches:
            return None
        return sorted(matches, key=lambda x: x[1].created_at, reverse=True)[0][1]

    def update_statistics(self, name: str, version: str, statistics: dict[str, Any]) -> None:
        """Update dataset statistics."""
        key = f"{name}:{version}"
        if key in self._datasets:
            self._datasets[key].statistics = statistics
            self._datasets[key].updated_at = datetime.utcnow()

    def update_quality_scores(self, name: str, version: str, scores: dict[str, float]) -> None:
        """Update quality assessment scores."""
        key = f"{name}:{version}"
        if key in self._datasets:
            self._datasets[key].quality_scores = scores
            self._datasets[key].updated_at = datetime.utcnow()

    def search_datasets(self, query: str | None = None, tags: list[str] | None = None) -> list[DatasetMetadata]:
        """Search datasets by name or tags."""
        results = list(self._datasets.values())
        if query:
            q = query.lower()
            results = [d for d in results if q in d.name.lower() or q in d.description.lower()]
        if tags:
            results = [d for d in results if any(t in d.tags for t in tags)]
        return results

    def list_datasets(self) -> list[DatasetMetadata]:
        """List all registered datasets."""
        return list(self._datasets.values())

    def delete_dataset(self, name: str, version: str) -> bool:
        """Delete a dataset from the catalog."""
        key = f"{name}:{version}"
        if key in self._datasets:
            del self._datasets[key]
            return True
        return False
