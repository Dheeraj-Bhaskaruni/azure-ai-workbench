"""
Dataset snapshotting for reproducibility.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, Field

from src.config.logging_config import get_logger

logger = get_logger(__name__)


class Snapshot(BaseModel):
    """A point-in-time snapshot of a dataset."""
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    dataset_name: str
    version: str
    snapshot_path: str = ""
    original_path: str = ""
    hash: str = ""
    size_bytes: int = 0
    num_files: int = 0
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=datetime.utcnow)
    created_by: Optional[str] = None
    tags: dict[str, str] = Field(default_factory=dict)


class SnapshotManager:
    """
    Manages dataset snapshots for reproducibility.
    Creates immutable copies of datasets with integrity verification.
    """

    def __init__(self, snapshot_dir: str = "./snapshots"):
        self._snapshot_dir = Path(snapshot_dir)
        self._snapshot_dir.mkdir(parents=True, exist_ok=True)
        self._snapshots: dict[str, Snapshot] = {}

    def create_snapshot(
        self,
        dataset_name: str,
        version: str,
        source_path: str,
        created_by: str | None = None,
        tags: dict[str, str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Snapshot:
        """
        Create an immutable snapshot of a dataset.
        Copies all files and computes integrity hashes.
        """
        source = Path(source_path)
        if not source.exists():
            raise FileNotFoundError(f"Source path does not exist: {source_path}")

        snapshot_id = str(uuid.uuid4())[:8]
        snapshot_path = self._snapshot_dir / dataset_name / f"{version}_{snapshot_id}"
        snapshot_path.mkdir(parents=True, exist_ok=True)

        # Copy files
        num_files = 0
        total_size = 0
        hash_inputs: list[str] = []

        if source.is_file():
            dest = snapshot_path / source.name
            shutil.copy2(source, dest)
            file_hash = self._hash_file(str(dest))
            hash_inputs.append(file_hash)
            num_files = 1
            total_size = dest.stat().st_size
        else:
            for item in sorted(source.rglob("*")):
                if item.is_file():
                    rel = item.relative_to(source)
                    dest = snapshot_path / rel
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(item, dest)
                    file_hash = self._hash_file(str(dest))
                    hash_inputs.append(file_hash)
                    num_files += 1
                    total_size += dest.stat().st_size

        # Compute aggregate hash
        combined_hash = hashlib.sha256(":".join(hash_inputs).encode()).hexdigest()

        # Save manifest
        manifest = {
            "dataset_name": dataset_name,
            "version": version,
            "hash": combined_hash,
            "num_files": num_files,
            "size_bytes": total_size,
            "created_at": datetime.utcnow().isoformat(),
            "file_hashes": hash_inputs,
        }
        manifest_path = snapshot_path / "_manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2))

        snapshot = Snapshot(
            id=snapshot_id,
            dataset_name=dataset_name,
            version=version,
            snapshot_path=str(snapshot_path),
            original_path=source_path,
            hash=combined_hash,
            size_bytes=total_size,
            num_files=num_files,
            metadata=metadata or {},
            created_by=created_by,
            tags=tags or {},
        )

        self._snapshots[snapshot.id] = snapshot
        logger.info(
            "Created snapshot",
            dataset=dataset_name,
            version=version,
            num_files=num_files,
            size_bytes=total_size,
        )
        return snapshot

    def get_snapshot(self, snapshot_id: str) -> Optional[Snapshot]:
        return self._snapshots.get(snapshot_id)

    def list_snapshots(self, dataset_name: str | None = None) -> list[Snapshot]:
        snapshots = list(self._snapshots.values())
        if dataset_name:
            snapshots = [s for s in snapshots if s.dataset_name == dataset_name]
        return sorted(snapshots, key=lambda s: s.created_at, reverse=True)

    def verify_integrity(self, snapshot_id: str) -> bool:
        """Verify that a snapshot has not been tampered with."""
        snapshot = self._snapshots.get(snapshot_id)
        if not snapshot:
            raise ValueError(f"Snapshot not found: {snapshot_id}")

        snapshot_path = Path(snapshot.snapshot_path)
        manifest_path = snapshot_path / "_manifest.json"

        if not manifest_path.exists():
            logger.error("Manifest not found", snapshot_id=snapshot_id)
            return False

        manifest = json.loads(manifest_path.read_text())
        expected_hash = manifest["hash"]
        expected_file_hashes = manifest["file_hashes"]

        # Recompute hashes
        actual_hashes: list[str] = []
        for item in sorted(snapshot_path.rglob("*")):
            if item.is_file() and item.name != "_manifest.json":
                actual_hashes.append(self._hash_file(str(item)))

        actual_combined = hashlib.sha256(":".join(actual_hashes).encode()).hexdigest()

        if actual_combined != expected_hash:
            logger.error("Integrity check failed", snapshot_id=snapshot_id)
            return False

        logger.info("Integrity verified", snapshot_id=snapshot_id)
        return True

    def restore_snapshot(self, snapshot_id: str, destination: str) -> str:
        """Restore a snapshot to a destination path."""
        snapshot = self._snapshots.get(snapshot_id)
        if not snapshot:
            raise ValueError(f"Snapshot not found: {snapshot_id}")

        dest = Path(destination)
        dest.mkdir(parents=True, exist_ok=True)

        source = Path(snapshot.snapshot_path)
        for item in source.rglob("*"):
            if item.is_file() and item.name != "_manifest.json":
                rel = item.relative_to(source)
                target = dest / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(item, target)

        logger.info("Restored snapshot", snapshot_id=snapshot_id, destination=destination)
        return str(dest)

    def delete_snapshot(self, snapshot_id: str) -> bool:
        """Delete a snapshot and its files."""
        snapshot = self._snapshots.pop(snapshot_id, None)
        if not snapshot:
            return False

        snapshot_path = Path(snapshot.snapshot_path)
        if snapshot_path.exists():
            shutil.rmtree(snapshot_path)

        logger.info("Deleted snapshot", snapshot_id=snapshot_id)
        return True

    @staticmethod
    def _hash_file(path: str) -> str:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                h.update(chunk)
        return h.hexdigest()
