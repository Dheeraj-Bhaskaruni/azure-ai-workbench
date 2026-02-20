"""
Tests for data management: dataset registry, feature store, validation, snapshots.
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np
import pytest

from src.data.dataset_registry import DatasetRegistry
from src.data.feature_store import FeatureDefinition, FeatureStore, LocalFeatureBackend
from src.data.data_validator import DataValidator
from src.data.snapshot import SnapshotManager


class TestDatasetRegistry:
    def test_register_and_get(self, tmp_dir: str) -> None:
        registry = DatasetRegistry(storage_path=tmp_dir)

        # Create a dummy file
        data_file = os.path.join(tmp_dir, "data.csv")
        Path(data_file).write_text("a,b\n1,2\n3,4\n")

        ds = registry.register(
            name="test-dataset",
            version="1.0.0",
            path=data_file,
            format="csv",
            schema={"a": "int", "b": "int"},
        )
        assert ds.name == "test-dataset"
        assert ds.hash != ""

        fetched = registry.get("test-dataset", "1.0.0")
        assert fetched is not None
        assert fetched.version == "1.0.0"

    def test_list_datasets(self, tmp_dir: str) -> None:
        registry = DatasetRegistry(storage_path=tmp_dir)
        registry.register("ds-a", "1.0", "/dev/null")
        registry.register("ds-b", "1.0", "/dev/null")
        assert len(registry.list_datasets()) == 2

    def test_duplicate_version(self, tmp_dir: str) -> None:
        registry = DatasetRegistry(storage_path=tmp_dir)
        registry.register("ds", "1.0", "/dev/null")
        with pytest.raises(ValueError):
            registry.register("ds", "1.0", "/dev/null")

    def test_delete(self, tmp_dir: str) -> None:
        registry = DatasetRegistry(storage_path=tmp_dir)
        registry.register("ds", "1.0", "/dev/null")
        assert registry.delete("ds", "1.0") is True
        assert registry.get("ds", "1.0") is None


class TestFeatureStore:
    def test_basic_crud(self) -> None:
        store = FeatureStore(backend=LocalFeatureBackend())
        store.create_feature_group("user_features", entity_key="user_id")

        store.ingest("user_features", "user_1", {"age": 25, "income": 50000})
        features = store.get_features("user_features", "user_1")
        assert features["age"] == 25
        assert features["income"] == 50000

    def test_batch_ingest(self) -> None:
        store = FeatureStore()
        store.create_feature_group("features")
        count = store.ingest_batch("features", {
            "e1": {"f1": 1.0, "f2": 2.0},
            "e2": {"f1": 3.0, "f2": 4.0},
        })
        assert count == 2
        assert store.get_features("features", "e1")["f1"] == 1.0

    def test_selective_features(self) -> None:
        store = FeatureStore()
        store.create_feature_group("features")
        store.ingest("features", "e1", {"f1": 1.0, "f2": 2.0, "f3": 3.0})
        result = store.get_features("features", "e1", feature_names=["f1", "f3"])
        assert "f2" not in result
        assert result["f1"] == 1.0

    def test_delete_entity(self) -> None:
        store = FeatureStore()
        store.create_feature_group("features")
        store.ingest("features", "e1", {"f1": 1.0})
        assert store.delete_entity("features", "e1") is True
        assert store.get_features("features", "e1") == {}

    def test_list_entities(self) -> None:
        store = FeatureStore()
        store.create_feature_group("features")
        store.ingest("features", "e1", {"f1": 1.0})
        store.ingest("features", "e2", {"f1": 2.0})
        entities = store.list_entities("features")
        assert len(entities) == 2


class TestDataValidator:
    def test_not_null(self) -> None:
        validator = DataValidator("test-data")
        validator.expect_column_values_to_not_be_null("col_a")

        data = {"col_a": np.array([1.0, 2.0, 3.0])}
        report = validator.validate(data)
        assert report.success

    def test_between(self) -> None:
        validator = DataValidator("test-data")
        validator.expect_column_values_to_be_between("col_a", min_value=0, max_value=10)

        data = {"col_a": np.array([1.0, 5.0, 9.0])}
        report = validator.validate(data)
        assert report.success

        data_fail = {"col_a": np.array([1.0, 15.0, 9.0])}
        report_fail = validator.validate(data_fail)
        assert not report_fail.success

    def test_mean_between(self) -> None:
        validator = DataValidator()
        validator.expect_column_mean_to_be_between("col", min_value=4.0, max_value=6.0)

        data = {"col": np.array([4.0, 5.0, 6.0])}
        report = validator.validate(data)
        assert report.success

    def test_multiple_expectations(self) -> None:
        validator = DataValidator("multi-test")
        validator.expect_column_values_to_not_be_null("a")
        validator.expect_column_values_to_be_between("a", 0, 100)
        validator.expect_column_mean_to_be_between("a", 40, 60)

        data = {"a": np.array([45.0, 50.0, 55.0])}
        report = validator.validate(data)
        assert report.success
        assert report.num_expectations == 3
        assert report.pass_rate == 1.0


class TestSnapshotManager:
    def test_create_and_verify(self, tmp_dir: str) -> None:
        # Create source data
        source = os.path.join(tmp_dir, "source")
        os.makedirs(source)
        Path(os.path.join(source, "data.csv")).write_text("a,b\n1,2\n")
        Path(os.path.join(source, "meta.json")).write_text('{"version": 1}')

        snapshot_dir = os.path.join(tmp_dir, "snapshots")
        manager = SnapshotManager(snapshot_dir=snapshot_dir)

        snapshot = manager.create_snapshot("test-ds", "1.0", source)
        assert snapshot.num_files == 2
        assert snapshot.size_bytes > 0

        # Verify integrity
        assert manager.verify_integrity(snapshot.id) is True

    def test_restore_snapshot(self, tmp_dir: str) -> None:
        source = os.path.join(tmp_dir, "source")
        os.makedirs(source)
        Path(os.path.join(source, "data.txt")).write_text("hello world")

        snapshot_dir = os.path.join(tmp_dir, "snapshots")
        manager = SnapshotManager(snapshot_dir=snapshot_dir)
        snapshot = manager.create_snapshot("ds", "1.0", source)

        restore_dir = os.path.join(tmp_dir, "restored")
        manager.restore_snapshot(snapshot.id, restore_dir)

        restored_file = os.path.join(restore_dir, "data.txt")
        assert os.path.exists(restored_file)
        assert Path(restored_file).read_text() == "hello world"

    def test_delete_snapshot(self, tmp_dir: str) -> None:
        source = os.path.join(tmp_dir, "source")
        os.makedirs(source)
        Path(os.path.join(source, "data.txt")).write_text("data")

        manager = SnapshotManager(snapshot_dir=os.path.join(tmp_dir, "snaps"))
        snapshot = manager.create_snapshot("ds", "1.0", source)
        assert manager.delete_snapshot(snapshot.id) is True
        assert manager.get_snapshot(snapshot.id) is None
