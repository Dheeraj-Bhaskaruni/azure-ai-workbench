"""
Model deployment strategies: Blue/Green, Canary, and Shadow.
"""
from __future__ import annotations

import uuid
from abc import ABC, abstractmethod
from datetime import datetime
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field

from src.config.logging_config import get_logger

logger = get_logger(__name__)


class DeploymentStatus(str, Enum):
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    ACTIVE = "active"
    ROLLING_BACK = "rolling_back"
    ROLLED_BACK = "rolled_back"
    COMPLETED = "completed"
    FAILED = "failed"


class DeploymentRecord(BaseModel):
    """Record of a model deployment."""
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    model_name: str
    model_version: str
    strategy: str
    environment: str = "production"
    status: DeploymentStatus = DeploymentStatus.PENDING
    previous_version: Optional[str] = None
    traffic_percentage: float = 0.0
    health_check_url: Optional[str] = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=datetime.utcnow)
    completed_at: Optional[datetime] = None
    error: Optional[str] = None


class DeploymentStrategy(ABC):
    """Abstract deployment strategy."""

    @property
    @abstractmethod
    def name(self) -> str:
        ...

    @abstractmethod
    def deploy(self, record: DeploymentRecord) -> DeploymentRecord:
        """Execute the deployment."""
        ...

    @abstractmethod
    def rollback(self, record: DeploymentRecord) -> DeploymentRecord:
        """Roll back the deployment."""
        ...

    @abstractmethod
    def get_status(self, record: DeploymentRecord) -> DeploymentRecord:
        """Get the current deployment status."""
        ...


class BlueGreenDeployer(DeploymentStrategy):
    """
    Blue/Green deployment: run two identical environments,
    switch traffic atomically from old (blue) to new (green).
    """

    @property
    def name(self) -> str:
        return "blue_green"

    def __init__(self) -> None:
        self._active_env: dict[str, str] = {}  # model_name -> "blue"|"green"
        self._versions: dict[str, dict[str, str]] = {}  # model_name -> {blue: version, green: version}

    def deploy(self, record: DeploymentRecord) -> DeploymentRecord:
        model = record.model_name
        current_env = self._active_env.get(model, "blue")
        target_env = "green" if current_env == "blue" else "blue"

        record.status = DeploymentStatus.IN_PROGRESS
        record.metadata["target_environment"] = target_env
        record.metadata["current_environment"] = current_env

        # Deploy to inactive environment
        if model not in self._versions:
            self._versions[model] = {}
        self._versions[model][target_env] = record.model_version

        logger.info(
            "Blue/Green deploy",
            model=model,
            version=record.model_version,
            from_env=current_env,
            to_env=target_env,
        )

        # Switch traffic
        self._active_env[model] = target_env
        record.traffic_percentage = 100.0
        record.status = DeploymentStatus.ACTIVE
        record.completed_at = datetime.utcnow()
        return record

    def rollback(self, record: DeploymentRecord) -> DeploymentRecord:
        model = record.model_name
        current_env = self._active_env.get(model, "blue")
        previous_env = "blue" if current_env == "green" else "green"

        record.status = DeploymentStatus.ROLLING_BACK
        self._active_env[model] = previous_env
        record.status = DeploymentStatus.ROLLED_BACK
        record.traffic_percentage = 0.0

        logger.info("Blue/Green rollback", model=model, to_env=previous_env)
        return record

    def get_status(self, record: DeploymentRecord) -> DeploymentRecord:
        return record


class CanaryDeployer(DeploymentStrategy):
    """
    Canary deployment: gradually shift traffic from old to new version.
    """

    @property
    def name(self) -> str:
        return "canary"

    def __init__(
        self,
        initial_weight: float = 0.1,
        step_weight: float = 0.1,
        max_weight: float = 1.0,
    ):
        self._initial_weight = initial_weight
        self._step_weight = step_weight
        self._max_weight = max_weight

    def deploy(self, record: DeploymentRecord) -> DeploymentRecord:
        record.status = DeploymentStatus.IN_PROGRESS
        record.traffic_percentage = self._initial_weight * 100
        record.metadata["canary_step"] = 1
        record.metadata["total_steps"] = int((self._max_weight - self._initial_weight) / self._step_weight) + 1

        logger.info(
            "Canary deploy started",
            model=record.model_name,
            version=record.model_version,
            initial_traffic=record.traffic_percentage,
        )
        return record

    def advance_canary(self, record: DeploymentRecord) -> DeploymentRecord:
        """Advance the canary to the next traffic step."""
        current_pct = record.traffic_percentage
        new_pct = min(current_pct + self._step_weight * 100, self._max_weight * 100)
        record.traffic_percentage = new_pct
        record.metadata["canary_step"] = record.metadata.get("canary_step", 0) + 1

        if new_pct >= self._max_weight * 100:
            record.status = DeploymentStatus.ACTIVE
            record.completed_at = datetime.utcnow()
            logger.info("Canary promotion complete", model=record.model_name, version=record.model_version)
        else:
            logger.info("Canary advanced", model=record.model_name, traffic=new_pct)

        return record

    def rollback(self, record: DeploymentRecord) -> DeploymentRecord:
        record.status = DeploymentStatus.ROLLED_BACK
        record.traffic_percentage = 0.0
        logger.info("Canary rolled back", model=record.model_name, version=record.model_version)
        return record

    def get_status(self, record: DeploymentRecord) -> DeploymentRecord:
        return record


class ShadowDeployer(DeploymentStrategy):
    """
    Shadow deployment: route production traffic to both old and new model,
    compare outputs without affecting users.
    """

    @property
    def name(self) -> str:
        return "shadow"

    def __init__(self) -> None:
        self._comparisons: dict[str, list[dict[str, Any]]] = {}

    def deploy(self, record: DeploymentRecord) -> DeploymentRecord:
        record.status = DeploymentStatus.IN_PROGRESS
        record.traffic_percentage = 100.0  # Shadow receives all traffic (as copy)
        record.metadata["mode"] = "shadow"
        self._comparisons[record.id] = []

        logger.info("Shadow deploy started", model=record.model_name, version=record.model_version)
        return record

    def record_comparison(self, deployment_id: str, primary_output: Any, shadow_output: Any, input_data: Any = None) -> None:
        """Record a comparison between primary and shadow outputs."""
        if deployment_id not in self._comparisons:
            self._comparisons[deployment_id] = []
        self._comparisons[deployment_id].append({
            "primary_output": primary_output,
            "shadow_output": shadow_output,
            "input_data": input_data,
            "match": primary_output == shadow_output,
            "timestamp": datetime.utcnow().isoformat(),
        })

    def get_comparison_stats(self, deployment_id: str) -> dict[str, Any]:
        """Get aggregated stats from shadow comparisons."""
        comparisons = self._comparisons.get(deployment_id, [])
        if not comparisons:
            return {"total": 0, "match_rate": 0.0}

        total = len(comparisons)
        matches = sum(1 for c in comparisons if c["match"])
        return {
            "total": total,
            "matches": matches,
            "match_rate": matches / total,
            "mismatch_rate": (total - matches) / total,
        }

    def promote(self, record: DeploymentRecord) -> DeploymentRecord:
        """Promote shadow to primary."""
        record.status = DeploymentStatus.ACTIVE
        record.metadata["mode"] = "primary"
        record.completed_at = datetime.utcnow()
        logger.info("Shadow promoted to primary", model=record.model_name, version=record.model_version)
        return record

    def rollback(self, record: DeploymentRecord) -> DeploymentRecord:
        record.status = DeploymentStatus.ROLLED_BACK
        record.traffic_percentage = 0.0
        logger.info("Shadow deployment rolled back", model=record.model_name)
        return record

    def get_status(self, record: DeploymentRecord) -> DeploymentRecord:
        stats = self.get_comparison_stats(record.id)
        record.metadata["comparison_stats"] = stats
        return record


class DeploymentManager:
    """Manages deployments across strategies."""

    def __init__(self) -> None:
        self._strategies: dict[str, DeploymentStrategy] = {
            "blue_green": BlueGreenDeployer(),
            "canary": CanaryDeployer(),
            "shadow": ShadowDeployer(),
        }
        self._deployments: dict[str, DeploymentRecord] = {}

    def register_strategy(self, name: str, strategy: DeploymentStrategy) -> None:
        self._strategies[name] = strategy

    def deploy(
        self,
        model_name: str,
        model_version: str,
        strategy: str = "blue_green",
        environment: str = "production",
        previous_version: str | None = None,
        **metadata: Any,
    ) -> DeploymentRecord:
        if strategy not in self._strategies:
            raise ValueError(f"Unknown strategy: {strategy}. Available: {list(self._strategies.keys())}")

        record = DeploymentRecord(
            model_name=model_name,
            model_version=model_version,
            strategy=strategy,
            environment=environment,
            previous_version=previous_version,
            metadata=metadata,
        )

        deployer = self._strategies[strategy]
        record = deployer.deploy(record)
        self._deployments[record.id] = record
        return record

    def rollback(self, deployment_id: str) -> DeploymentRecord:
        record = self._deployments.get(deployment_id)
        if not record:
            raise ValueError(f"Deployment not found: {deployment_id}")
        deployer = self._strategies[record.strategy]
        record = deployer.rollback(record)
        return record

    def get_deployment(self, deployment_id: str) -> Optional[DeploymentRecord]:
        return self._deployments.get(deployment_id)

    def list_deployments(self, model_name: str | None = None) -> list[DeploymentRecord]:
        deployments = list(self._deployments.values())
        if model_name:
            deployments = [d for d in deployments if d.model_name == model_name]
        return sorted(deployments, key=lambda d: d.created_at, reverse=True)
