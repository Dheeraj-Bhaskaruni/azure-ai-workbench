"""
Artifact storage backends: local filesystem and MinIO/S3.
"""
from __future__ import annotations

import hashlib
import os
import shutil
from abc import ABC, abstractmethod
from pathlib import Path
from typing import BinaryIO, Optional

from src.config.logging_config import get_logger

logger = get_logger(__name__)


class StorageBackend(ABC):
    """Abstract storage backend for model artifacts."""

    @abstractmethod
    def upload(self, source_path: str, destination_key: str) -> str:
        """Upload a file and return the storage URI."""
        ...

    @abstractmethod
    def download(self, key: str, destination_path: str) -> str:
        """Download a file and return the local path."""
        ...

    @abstractmethod
    def delete(self, key: str) -> bool:
        """Delete a file from storage."""
        ...

    @abstractmethod
    def exists(self, key: str) -> bool:
        """Check if a file exists in storage."""
        ...

    @abstractmethod
    def list_files(self, prefix: str = "") -> list[str]:
        """List files with a given prefix."""
        ...

    @abstractmethod
    def get_uri(self, key: str) -> str:
        """Get the full URI for a storage key."""
        ...

    @staticmethod
    def compute_hash(file_path: str, algorithm: str = "sha256") -> str:
        """Compute a file hash."""
        h = hashlib.new(algorithm)
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                h.update(chunk)
        return h.hexdigest()

    @staticmethod
    def get_file_size(file_path: str) -> int:
        return os.path.getsize(file_path)


class LocalStorage(StorageBackend):
    """Local filesystem storage backend."""

    def __init__(self, base_path: str = "./storage"):
        self._base = Path(base_path)
        self._base.mkdir(parents=True, exist_ok=True)
        logger.info("Local storage initialized", base_path=str(self._base))

    def _full_path(self, key: str) -> Path:
        return self._base / key

    def upload(self, source_path: str, destination_key: str) -> str:
        dest = self._full_path(destination_key)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_path, dest)
        logger.info("Uploaded file", source=source_path, destination=str(dest))
        return self.get_uri(destination_key)

    def download(self, key: str, destination_path: str) -> str:
        source = self._full_path(key)
        if not source.exists():
            raise FileNotFoundError(f"File not found in storage: {key}")
        dest = Path(destination_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, dest)
        return str(dest)

    def delete(self, key: str) -> bool:
        path = self._full_path(key)
        if path.exists():
            path.unlink()
            logger.info("Deleted file", key=key)
            return True
        return False

    def exists(self, key: str) -> bool:
        return self._full_path(key).exists()

    def list_files(self, prefix: str = "") -> list[str]:
        prefix_path = self._base / prefix if prefix else self._base
        if not prefix_path.exists():
            return []
        files: list[str] = []
        for p in prefix_path.rglob("*"):
            if p.is_file():
                files.append(str(p.relative_to(self._base)))
        return sorted(files)

    def get_uri(self, key: str) -> str:
        return f"file://{self._full_path(key).resolve()}"


class MinIOStorage(StorageBackend):
    """MinIO/S3-compatible object storage backend."""

    def __init__(
        self,
        endpoint: str = "localhost:9000",
        access_key: str = "minioadmin",
        secret_key: str = "minioadmin",
        bucket: str = "mlops-models",
        secure: bool = False,
    ):
        try:
            from minio import Minio
        except ImportError:
            raise ImportError("minio is required: pip install minio")

        self._client = Minio(endpoint, access_key=access_key, secret_key=secret_key, secure=secure)
        self._bucket = bucket
        self._ensure_bucket()
        logger.info("MinIO storage initialized", endpoint=endpoint, bucket=bucket)

    def _ensure_bucket(self) -> None:
        if not self._client.bucket_exists(self._bucket):
            self._client.make_bucket(self._bucket)
            logger.info("Created MinIO bucket", bucket=self._bucket)

    def upload(self, source_path: str, destination_key: str) -> str:
        self._client.fput_object(self._bucket, destination_key, source_path)
        logger.info("Uploaded to MinIO", key=destination_key)
        return self.get_uri(destination_key)

    def download(self, key: str, destination_path: str) -> str:
        dest = Path(destination_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        self._client.fget_object(self._bucket, key, str(dest))
        return str(dest)

    def delete(self, key: str) -> bool:
        try:
            self._client.remove_object(self._bucket, key)
            logger.info("Deleted from MinIO", key=key)
            return True
        except Exception as e:
            logger.error("Failed to delete from MinIO", key=key, error=str(e))
            return False

    def exists(self, key: str) -> bool:
        try:
            self._client.stat_object(self._bucket, key)
            return True
        except Exception:
            return False

    def list_files(self, prefix: str = "") -> list[str]:
        objects = self._client.list_objects(self._bucket, prefix=prefix, recursive=True)
        return sorted([obj.object_name for obj in objects])

    def get_uri(self, key: str) -> str:
        return f"s3://{self._bucket}/{key}"


def create_storage(backend: str = "local", **kwargs) -> StorageBackend:
    """Factory function for creating storage backends."""
    if backend == "local":
        return LocalStorage(**kwargs)
    elif backend in ("minio", "s3"):
        return MinIOStorage(**kwargs)
    else:
        raise ValueError(f"Unknown storage backend: {backend}")
