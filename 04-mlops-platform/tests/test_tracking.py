"""
Tests for experiment tracking models and comparison.
"""
from __future__ import annotations

import pytest

from src.tracking.models import (
    Artifact,
    ArtifactType,
    Experiment,
    MetricHistory,
    ModelVersion,
    Run,
    RunStatus,
)
from src.tracking.comparison import ExperimentComparator, RunComparison


class TestMetricHistory:
    def test_append_and_latest(self) -> None:
        history = MetricHistory(name="loss")
        history.append(0.5, step=0)
        history.append(0.3, step=1)
        history.append(0.1, step=2)
        assert history.latest == 0.1
        assert history.best == 0.1
        assert len(history.values) == 3

    def test_empty_history(self) -> None:
        history = MetricHistory(name="loss")
        assert history.latest is None
        assert history.best is None


class TestRun:
    def test_lifecycle(self) -> None:
        run = Run(experiment_id="exp-1", name="test-run")
        assert run.status == RunStatus.CREATED

        run.start()
        assert run.status == RunStatus.RUNNING
        assert run.start_time is not None

        run.log_param("lr", 0.01)
        run.log_metric("loss", 0.5, step=0)
        run.log_metric("loss", 0.3, step=1)

        run.complete()
        assert run.status == RunStatus.COMPLETED
        assert run.end_time is not None
        assert run.duration_seconds is not None
        assert run.duration_seconds >= 0

    def test_fail(self) -> None:
        run = Run(experiment_id="exp-1")
        run.start()
        run.fail("OOM error")
        assert run.status == RunStatus.FAILED
        assert run.error_message == "OOM error"

    def test_metric_summary(self) -> None:
        run = Run(experiment_id="exp-1")
        run.log_metric("acc", 0.9, step=0)
        run.log_metric("loss", 0.1, step=0)
        summary = run.get_metric_summary()
        assert summary["acc"] == 0.9
        assert summary["loss"] == 0.1

    def test_add_artifact(self) -> None:
        run = Run(experiment_id="exp-1")
        art = Artifact(name="model.pt", artifact_type=ArtifactType.MODEL, path="/tmp/model.pt")
        run.add_artifact(art)
        assert len(run.artifacts) == 1


class TestExperiment:
    def test_create_run(self) -> None:
        exp = Experiment(name="test")
        run = exp.create_run(name="run-1")
        assert len(exp.runs) == 1
        assert run.experiment_id == exp.id

    def test_get_best_run(self, sample_experiment: Experiment) -> None:
        # run-2 has accuracy=0.93 which is higher
        best = sample_experiment.get_best_run("accuracy", minimize=False)
        assert best is not None
        assert best.name == "run-2"

        # For loss, run-2 has 0.15 which is lower
        best_loss = sample_experiment.get_best_run("loss", minimize=True)
        assert best_loss is not None
        assert best_loss.name == "run-2"

    def test_completed_runs(self, sample_experiment: Experiment) -> None:
        assert len(sample_experiment.completed_runs) == 2


class TestExperimentComparator:
    def test_compare_runs(self, sample_experiment: Experiment) -> None:
        comparison = ExperimentComparator.compare_runs(sample_experiment.runs)
        assert isinstance(comparison, RunComparison)
        assert len(comparison.run_ids) == 2
        assert len(comparison.metrics_table) > 0
        assert len(comparison.params_table) > 0

    def test_rank_runs(self, sample_experiment: Experiment) -> None:
        ranked = ExperimentComparator.rank_runs(sample_experiment.runs, "accuracy", minimize=False)
        assert ranked[0][0] == 1  # rank 1
        assert ranked[0][2] == 0.93  # highest accuracy

    def test_diff_params(self, sample_experiment: Experiment) -> None:
        comparison = ExperimentComparator.compare_runs(sample_experiment.runs)
        diff = comparison.diff_params
        # learning_rate and batch_size differ between runs
        assert len(diff) >= 2

    def test_metric_correlation(self, sample_experiment: Experiment) -> None:
        corr = ExperimentComparator.metric_correlation(sample_experiment.runs, "accuracy", "loss")
        # With only 2 data points, correlation should be computable
        if corr is not None:
            assert -1.0 <= corr <= 1.0


class TestModelVersion:
    def test_promote(self) -> None:
        from src.tracking.models import ModelStage
        mv = ModelVersion(model_name="test-model", version="1.0.0")
        assert mv.stage == ModelStage.NONE
        mv.promote(ModelStage.STAGING)
        assert mv.stage == ModelStage.STAGING

    def test_approve(self) -> None:
        mv = ModelVersion(model_name="test-model", version="1.0.0")
        mv.approve("alice")
        mv.approve("bob")
        mv.approve("alice")  # duplicate
        assert len(mv.approved_by) == 2
