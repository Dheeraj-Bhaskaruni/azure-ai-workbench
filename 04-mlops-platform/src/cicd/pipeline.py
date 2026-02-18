"""
State machine pipeline orchestrator for ML CI/CD.
"""
from __future__ import annotations

import uuid
from datetime import datetime
from enum import Enum
from typing import Any, Callable, Optional

from pydantic import BaseModel, Field

from src.config.logging_config import get_logger

logger = get_logger(__name__)


class PipelineState(str, Enum):
    CREATED = "created"
    VALIDATING = "validating"
    TESTING = "testing"
    EVALUATING = "evaluating"
    AWAITING_APPROVAL = "awaiting_approval"
    DEPLOYING = "deploying"
    MONITORING = "monitoring"
    COMPLETED = "completed"
    FAILED = "failed"
    ROLLED_BACK = "rolled_back"


# Valid state transitions
TRANSITIONS: dict[PipelineState, list[PipelineState]] = {
    PipelineState.CREATED: [PipelineState.VALIDATING, PipelineState.FAILED],
    PipelineState.VALIDATING: [PipelineState.TESTING, PipelineState.FAILED],
    PipelineState.TESTING: [PipelineState.EVALUATING, PipelineState.FAILED],
    PipelineState.EVALUATING: [PipelineState.AWAITING_APPROVAL, PipelineState.FAILED],
    PipelineState.AWAITING_APPROVAL: [PipelineState.DEPLOYING, PipelineState.FAILED],
    PipelineState.DEPLOYING: [PipelineState.MONITORING, PipelineState.FAILED, PipelineState.ROLLED_BACK],
    PipelineState.MONITORING: [PipelineState.COMPLETED, PipelineState.ROLLED_BACK, PipelineState.FAILED],
    PipelineState.COMPLETED: [],
    PipelineState.FAILED: [],
    PipelineState.ROLLED_BACK: [],
}


class StepResult(BaseModel):
    """Result of a pipeline step execution."""
    step_name: str
    status: str  # success, failed, skipped
    duration_seconds: float = 0.0
    message: str = ""
    details: dict[str, Any] = Field(default_factory=dict)
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class PipelineConfig(BaseModel):
    """Configuration for a CI/CD pipeline."""
    model_name: str
    model_version: str
    target_stage: str = "production"
    auto_approve: bool = False
    skip_validation: bool = False
    deployment_strategy: str = "blue_green"
    rollback_on_failure: bool = True
    notification_channels: list[str] = Field(default_factory=list)
    custom_validators: list[str] = Field(default_factory=list)
    timeout_seconds: int = 3600
    metadata: dict[str, Any] = Field(default_factory=dict)


class Pipeline(BaseModel):
    """A CI/CD pipeline instance with state machine transitions."""
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    config: PipelineConfig
    state: PipelineState = PipelineState.CREATED
    steps: list[StepResult] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)
    error: Optional[str] = None

    def transition_to(self, new_state: PipelineState) -> None:
        """Transition to a new state, enforcing valid transitions."""
        valid = TRANSITIONS.get(self.state, [])
        if new_state not in valid:
            raise ValueError(
                f"Invalid transition from {self.state} to {new_state}. "
                f"Valid transitions: {[s.value for s in valid]}"
            )
        old_state = self.state
        self.state = new_state
        self.updated_at = datetime.utcnow()
        logger.info("Pipeline state transition", pipeline_id=self.id, from_state=old_state.value, to_state=new_state.value)

    def add_step_result(self, result: StepResult) -> None:
        self.steps.append(result)
        self.updated_at = datetime.utcnow()

    @property
    def is_terminal(self) -> bool:
        return self.state in {PipelineState.COMPLETED, PipelineState.FAILED, PipelineState.ROLLED_BACK}

    @property
    def duration_seconds(self) -> float:
        if self.steps:
            return sum(s.duration_seconds for s in self.steps)
        return 0.0


StepHandler = Callable[[Pipeline], StepResult]


class PipelineOrchestrator:
    """
    Orchestrates ML CI/CD pipelines through a state machine.
    Registers step handlers for each state and executes them in order.
    """

    def __init__(self) -> None:
        self._handlers: dict[PipelineState, StepHandler] = {}
        self._pipelines: dict[str, Pipeline] = {}
        self._hooks: dict[str, list[Callable[[Pipeline, PipelineState], None]]] = {
            "pre_transition": [],
            "post_transition": [],
        }

    def register_handler(self, state: PipelineState, handler: StepHandler) -> None:
        """Register a handler function for a pipeline state."""
        self._handlers[state] = handler

    def register_hook(self, hook_type: str, callback: Callable[[Pipeline, PipelineState], None]) -> None:
        """Register a pre/post transition hook."""
        if hook_type not in self._hooks:
            raise ValueError(f"Invalid hook type: {hook_type}")
        self._hooks[hook_type].append(callback)

    def create_pipeline(self, config: PipelineConfig) -> Pipeline:
        """Create a new pipeline."""
        pipeline = Pipeline(config=config)
        self._pipelines[pipeline.id] = pipeline
        logger.info("Created pipeline", pipeline_id=pipeline.id, model=config.model_name, version=config.model_version)
        return pipeline

    def get_pipeline(self, pipeline_id: str) -> Optional[Pipeline]:
        return self._pipelines.get(pipeline_id)

    def list_pipelines(self, model_name: str | None = None, state: PipelineState | None = None) -> list[Pipeline]:
        results = list(self._pipelines.values())
        if model_name:
            results = [p for p in results if p.config.model_name == model_name]
        if state:
            results = [p for p in results if p.state == state]
        return sorted(results, key=lambda p: p.created_at, reverse=True)

    def _execute_step(self, pipeline: Pipeline, target_state: PipelineState) -> StepResult:
        """Execute the handler for a state transition."""
        handler = self._handlers.get(target_state)
        if handler is None:
            return StepResult(step_name=target_state.value, status="skipped", message="No handler registered")

        start = datetime.utcnow()
        try:
            result = handler(pipeline)
            result.duration_seconds = (datetime.utcnow() - start).total_seconds()
            return result
        except Exception as e:
            duration = (datetime.utcnow() - start).total_seconds()
            return StepResult(
                step_name=target_state.value,
                status="failed",
                message=str(e),
                duration_seconds=duration,
            )

    def _run_hooks(self, hook_type: str, pipeline: Pipeline, state: PipelineState) -> None:
        for callback in self._hooks.get(hook_type, []):
            try:
                callback(pipeline, state)
            except Exception as e:
                logger.warning("Hook failed", hook_type=hook_type, error=str(e))

    def run_pipeline(self, pipeline_id: str) -> Pipeline:
        """
        Execute the pipeline through its state machine.
        Proceeds from CREATED to COMPLETED or FAILED.
        """
        pipeline = self._pipelines.get(pipeline_id)
        if pipeline is None:
            raise ValueError(f"Pipeline not found: {pipeline_id}")

        # Define the standard execution order
        execution_order = [
            PipelineState.VALIDATING,
            PipelineState.TESTING,
            PipelineState.EVALUATING,
            PipelineState.AWAITING_APPROVAL,
            PipelineState.DEPLOYING,
            PipelineState.MONITORING,
            PipelineState.COMPLETED,
        ]

        for target_state in execution_order:
            if pipeline.is_terminal:
                break

            # Skip validation if configured
            if target_state == PipelineState.VALIDATING and pipeline.config.skip_validation:
                continue

            # Auto-approve if configured
            if target_state == PipelineState.AWAITING_APPROVAL and pipeline.config.auto_approve:
                pipeline.transition_to(target_state)
                pipeline.add_step_result(StepResult(step_name="approval", status="success", message="Auto-approved"))
                continue

            # Run pre-transition hooks
            self._run_hooks("pre_transition", pipeline, target_state)

            # Execute the step
            result = self._execute_step(pipeline, target_state)
            pipeline.add_step_result(result)

            if result.status == "failed":
                pipeline.transition_to(PipelineState.FAILED)
                pipeline.error = result.message
                logger.error("Pipeline failed", pipeline_id=pipeline_id, step=target_state.value, error=result.message)
                break
            else:
                pipeline.transition_to(target_state)

            # Run post-transition hooks
            self._run_hooks("post_transition", pipeline, target_state)

        return pipeline

    def retry_pipeline(self, pipeline_id: str) -> Pipeline:
        """Retry a failed pipeline from the failed step."""
        pipeline = self._pipelines.get(pipeline_id)
        if pipeline is None:
            raise ValueError(f"Pipeline not found: {pipeline_id}")
        if pipeline.state != PipelineState.FAILED:
            raise ValueError(f"Can only retry failed pipelines, current state: {pipeline.state}")

        # Create a new pipeline with the same config
        new_pipeline = self.create_pipeline(pipeline.config)
        return self.run_pipeline(new_pipeline.id)
