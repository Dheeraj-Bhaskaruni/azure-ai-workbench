"""
Tests for CI/CD pipeline orchestration.
"""
from __future__ import annotations

import pytest

from src.cicd.pipeline import (
    Pipeline,
    PipelineConfig,
    PipelineOrchestrator,
    PipelineState,
    StepResult,
)


class TestPipeline:
    def test_valid_transition(self) -> None:
        config = PipelineConfig(model_name="model", model_version="1.0.0")
        pipeline = Pipeline(config=config)
        assert pipeline.state == PipelineState.CREATED

        pipeline.transition_to(PipelineState.VALIDATING)
        assert pipeline.state == PipelineState.VALIDATING

    def test_invalid_transition(self) -> None:
        config = PipelineConfig(model_name="model", model_version="1.0.0")
        pipeline = Pipeline(config=config)

        with pytest.raises(ValueError, match="Invalid transition"):
            pipeline.transition_to(PipelineState.DEPLOYING)

    def test_is_terminal(self) -> None:
        config = PipelineConfig(model_name="model", model_version="1.0.0")
        pipeline = Pipeline(config=config)
        assert not pipeline.is_terminal

        pipeline.transition_to(PipelineState.FAILED)
        assert pipeline.is_terminal


class TestPipelineOrchestrator:
    def test_create_pipeline(self, pipeline_orchestrator: PipelineOrchestrator) -> None:
        config = PipelineConfig(model_name="model", model_version="1.0.0")
        pipeline = pipeline_orchestrator.create_pipeline(config)
        assert pipeline.state == PipelineState.CREATED

    def test_get_pipeline(self, pipeline_orchestrator: PipelineOrchestrator) -> None:
        config = PipelineConfig(model_name="model", model_version="1.0.0")
        pipeline = pipeline_orchestrator.create_pipeline(config)

        fetched = pipeline_orchestrator.get_pipeline(pipeline.id)
        assert fetched is not None
        assert fetched.id == pipeline.id

    def test_list_pipelines(self, pipeline_orchestrator: PipelineOrchestrator) -> None:
        for i in range(3):
            config = PipelineConfig(model_name=f"model-{i}", model_version="1.0.0")
            pipeline_orchestrator.create_pipeline(config)

        all_pipelines = pipeline_orchestrator.list_pipelines()
        assert len(all_pipelines) == 3

        filtered = pipeline_orchestrator.list_pipelines(model_name="model-1")
        assert len(filtered) == 1

    def test_run_pipeline_with_handlers(self, pipeline_orchestrator: PipelineOrchestrator) -> None:
        # Register handlers that always succeed
        for state in [PipelineState.VALIDATING, PipelineState.TESTING, PipelineState.EVALUATING,
                      PipelineState.AWAITING_APPROVAL, PipelineState.DEPLOYING,
                      PipelineState.MONITORING, PipelineState.COMPLETED]:
            pipeline_orchestrator.register_handler(
                state,
                lambda p, s=state: StepResult(step_name=s.value, status="success"),
            )

        config = PipelineConfig(model_name="model", model_version="1.0.0", auto_approve=True)
        pipeline = pipeline_orchestrator.create_pipeline(config)
        result = pipeline_orchestrator.run_pipeline(pipeline.id)

        assert result.state == PipelineState.COMPLETED
        assert len(result.steps) > 0

    def test_run_pipeline_failure(self, pipeline_orchestrator: PipelineOrchestrator) -> None:
        # Register a handler that fails at testing
        pipeline_orchestrator.register_handler(
            PipelineState.VALIDATING,
            lambda p: StepResult(step_name="validating", status="success"),
        )
        pipeline_orchestrator.register_handler(
            PipelineState.TESTING,
            lambda p: StepResult(step_name="testing", status="failed", message="Tests failed"),
        )

        config = PipelineConfig(model_name="model", model_version="1.0.0")
        pipeline = pipeline_orchestrator.create_pipeline(config)
        result = pipeline_orchestrator.run_pipeline(pipeline.id)

        assert result.state == PipelineState.FAILED
        assert result.error == "Tests failed"

    def test_hooks(self, pipeline_orchestrator: PipelineOrchestrator) -> None:
        hook_calls: list[str] = []

        def pre_hook(pipeline: Pipeline, state: PipelineState) -> None:
            hook_calls.append(f"pre_{state.value}")

        def post_hook(pipeline: Pipeline, state: PipelineState) -> None:
            hook_calls.append(f"post_{state.value}")

        pipeline_orchestrator.register_hook("pre_transition", pre_hook)
        pipeline_orchestrator.register_hook("post_transition", post_hook)

        config = PipelineConfig(model_name="model", model_version="1.0.0", auto_approve=True)
        pipeline = pipeline_orchestrator.create_pipeline(config)
        pipeline_orchestrator.run_pipeline(pipeline.id)

        assert len(hook_calls) > 0
