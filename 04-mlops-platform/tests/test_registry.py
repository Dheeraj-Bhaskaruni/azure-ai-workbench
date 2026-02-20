"""
Tests for model registry, versioning, and approval workflow.
"""
from __future__ import annotations

import pytest

from src.registry.registry import ModelRegistry
from src.registry.versioning import BumpType, SemanticVersion, VersionManager, is_compatible
from src.registry.approval import (
    ApprovalDecision,
    ApprovalPolicy,
    ApprovalStatus,
    ApprovalWorkflow,
)


class TestModelRegistry:
    def test_register_and_get_model(self, db_registry: ModelRegistry) -> None:
        model = db_registry.register_model("test-model", description="A test model", owner="alice")
        assert model.name == "test-model"

        fetched = db_registry.get_model("test-model")
        assert fetched is not None
        assert fetched.name == "test-model"

    def test_list_models(self, db_registry: ModelRegistry) -> None:
        db_registry.register_model("model-a")
        db_registry.register_model("model-b")
        models = db_registry.list_models()
        assert len(models) == 2

    def test_delete_model(self, db_registry: ModelRegistry) -> None:
        db_registry.register_model("to-delete")
        assert db_registry.delete_model("to-delete") is True
        assert db_registry.get_model("to-delete") is None

    def test_create_and_list_versions(self, db_registry: ModelRegistry) -> None:
        db_registry.register_model("my-model")
        db_registry.create_version("my-model", "1.0.0", framework="pytorch")
        db_registry.create_version("my-model", "1.1.0", framework="pytorch")

        versions = db_registry.list_versions("my-model")
        assert len(versions) == 2

    def test_transition_stage(self, db_registry: ModelRegistry) -> None:
        db_registry.register_model("my-model")
        db_registry.create_version("my-model", "1.0.0")

        record = db_registry.transition_stage("my-model", "1.0.0", "staging")
        assert record is not None
        assert record.stage == "staging"

        record = db_registry.transition_stage("my-model", "1.0.0", "production")
        assert record.stage == "production"

    def test_invalid_stage_transition(self, db_registry: ModelRegistry) -> None:
        with pytest.raises(ValueError):
            db_registry.transition_stage("model", "1.0.0", "invalid_stage")

    def test_production_archives_previous(self, db_registry: ModelRegistry) -> None:
        db_registry.register_model("my-model")
        db_registry.create_version("my-model", "1.0.0")
        db_registry.create_version("my-model", "2.0.0")

        db_registry.transition_stage("my-model", "1.0.0", "production")
        db_registry.transition_stage("my-model", "2.0.0", "production")

        v1 = db_registry.get_version("my-model", "1.0.0")
        assert v1 is not None
        assert v1.stage == "archived"


class TestSemanticVersion:
    def test_parse(self) -> None:
        v = SemanticVersion.parse("1.2.3")
        assert v.major == 1
        assert v.minor == 2
        assert v.patch == 3

    def test_parse_with_prerelease(self) -> None:
        v = SemanticVersion.parse("1.0.0-beta.1")
        assert v.prerelease == "beta.1"

    def test_parse_with_build(self) -> None:
        v = SemanticVersion.parse("1.0.0+build.123")
        assert v.build == "build.123"

    def test_parse_invalid(self) -> None:
        with pytest.raises(ValueError):
            SemanticVersion.parse("not-a-version")

    def test_bump(self) -> None:
        v = SemanticVersion(1, 2, 3)
        assert str(v.bump(BumpType.MAJOR)) == "2.0.0"
        assert str(v.bump(BumpType.MINOR)) == "1.3.0"
        assert str(v.bump(BumpType.PATCH)) == "1.2.4"

    def test_ordering(self) -> None:
        v1 = SemanticVersion.parse("1.0.0")
        v2 = SemanticVersion.parse("1.1.0")
        v3 = SemanticVersion.parse("2.0.0")
        assert v1 < v2 < v3


class TestVersionManager:
    def test_register_and_get(self) -> None:
        vm = VersionManager()
        vm.register_version("model", "1.0.0")
        vm.register_version("model", "1.1.0")

        latest = vm.get_latest("model")
        assert latest is not None
        assert str(latest) == "1.1.0"

    def test_duplicate_version(self) -> None:
        vm = VersionManager()
        vm.register_version("model", "1.0.0")
        with pytest.raises(ValueError):
            vm.register_version("model", "1.0.0")

    def test_get_next_version(self) -> None:
        vm = VersionManager()
        vm.register_version("model", "1.0.0")
        assert str(vm.get_next_version("model", BumpType.PATCH)) == "1.0.1"
        assert str(vm.get_next_version("model", BumpType.MINOR)) == "1.1.0"


class TestIsCompatible:
    def test_caret(self) -> None:
        v = SemanticVersion.parse("1.5.0")
        assert is_compatible(v, "^1.0.0") is True
        assert is_compatible(v, "^2.0.0") is False

    def test_tilde(self) -> None:
        v = SemanticVersion.parse("1.2.5")
        assert is_compatible(v, "~1.2.0") is True
        assert is_compatible(v, "~1.3.0") is False

    def test_gte(self) -> None:
        v = SemanticVersion.parse("2.0.0")
        assert is_compatible(v, ">=1.0.0") is True
        assert is_compatible(v, ">=3.0.0") is False


class TestApprovalWorkflow:
    def test_auto_approve_staging(self) -> None:
        workflow = ApprovalWorkflow()
        req = workflow.request_approval("model", "1.0.0", "staging", "alice")
        assert req.status == ApprovalStatus.APPROVED

    def test_require_approval_production(self) -> None:
        policy = ApprovalPolicy(required_approvals=2, auto_approve_for_stages=[])
        workflow = ApprovalWorkflow(default_policy=policy)

        req = workflow.request_approval("model", "1.0.0", "production", "alice")
        assert req.status == ApprovalStatus.PENDING

        workflow.submit_decision(req.id, "bob", ApprovalDecision.APPROVE)
        assert req.status == ApprovalStatus.PENDING
        assert req.approval_count == 1

        workflow.submit_decision(req.id, "charlie", ApprovalDecision.APPROVE)
        assert req.status == ApprovalStatus.APPROVED

    def test_rejection(self) -> None:
        policy = ApprovalPolicy(required_approvals=2, auto_approve_for_stages=[])
        workflow = ApprovalWorkflow(default_policy=policy)

        req = workflow.request_approval("model", "1.0.0", "production", "alice")
        workflow.submit_decision(req.id, "bob", ApprovalDecision.REJECT, comment="Metrics too low")
        assert req.status == ApprovalStatus.REJECTED

    def test_self_approval_blocked(self) -> None:
        policy = ApprovalPolicy(required_approvals=1, auto_approve_for_stages=[], allow_self_approval=False)
        workflow = ApprovalWorkflow(default_policy=policy)

        req = workflow.request_approval("model", "1.0.0", "production", "alice")
        with pytest.raises(ValueError, match="different from request creator"):
            workflow.submit_decision(req.id, "alice", ApprovalDecision.APPROVE)

    def test_duplicate_decision(self) -> None:
        policy = ApprovalPolicy(required_approvals=2, auto_approve_for_stages=[])
        workflow = ApprovalWorkflow(default_policy=policy)

        req = workflow.request_approval("model", "1.0.0", "production", "alice")
        workflow.submit_decision(req.id, "bob", ApprovalDecision.APPROVE)
        with pytest.raises(ValueError, match="already submitted"):
            workflow.submit_decision(req.id, "bob", ApprovalDecision.APPROVE)
