"""
MLflow-backed experiment tracker implementation.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Optional

from src.config.logging_config import get_logger
from src.tracking.models import (
    Artifact,
    ArtifactType,
    Experiment,
    Metric,
    MetricHistory,
    Run,
    RunStatus,
)
from src.tracking.tracker import ExperimentTracker, TrackerFactory

logger = get_logger(__name__)


class MLflowTracker(ExperimentTracker):
    """
    Experiment tracker backed by MLflow.
    Wraps the MLflow client to conform to our abstract interface.
    """

    def __init__(self, tracking_uri: str = "http://localhost:5000", artifact_root: str = "./mlflow-artifacts"):
        try:
            import mlflow
            from mlflow.tracking import MlflowClient
        except ImportError:
            raise ImportError("mlflow is required: pip install mlflow")

        self._mlflow = mlflow
        mlflow.set_tracking_uri(tracking_uri)
        self._client = MlflowClient(tracking_uri=tracking_uri)
        self._artifact_root = artifact_root
        self._runs_cache: dict[str, Run] = {}
        logger.info("MLflow tracker initialized", tracking_uri=tracking_uri)

    def create_experiment(self, name: str, description: str = "", tags: dict[str, str] | None = None) -> Experiment:
        tags = tags or {}
        exp_id = self._client.create_experiment(name, artifact_location=self._artifact_root, tags=tags)
        experiment = Experiment(id=str(exp_id), name=name, description=description, tags=tags)
        logger.info("Created experiment", experiment_id=exp_id, name=name)
        return experiment

    def get_experiment(self, experiment_id: str) -> Optional[Experiment]:
        try:
            exp = self._client.get_experiment(experiment_id)
        except Exception:
            return None
        if exp is None:
            return None
        return Experiment(
            id=str(exp.experiment_id),
            name=exp.name,
            tags=dict(exp.tags) if exp.tags else {},
        )

    def list_experiments(self, tags: dict[str, str] | None = None) -> list[Experiment]:
        experiments = self._client.search_experiments()
        results: list[Experiment] = []
        for exp in experiments:
            if tags:
                exp_tags = dict(exp.tags) if exp.tags else {}
                if not all(exp_tags.get(k) == v for k, v in tags.items()):
                    continue
            results.append(Experiment(
                id=str(exp.experiment_id),
                name=exp.name,
                tags=dict(exp.tags) if exp.tags else {},
            ))
        return results

    def delete_experiment(self, experiment_id: str) -> bool:
        try:
            self._client.delete_experiment(experiment_id)
            return True
        except Exception as e:
            logger.error("Failed to delete experiment", experiment_id=experiment_id, error=str(e))
            return False

    def start_run(self, experiment_id: str, run_name: str = "", tags: dict[str, str] | None = None) -> Run:
        tags = tags or {}
        mlflow_run = self._client.create_run(experiment_id, tags=tags)
        run_id = mlflow_run.info.run_id
        run = Run(
            id=run_id,
            experiment_id=experiment_id,
            name=run_name,
            status=RunStatus.RUNNING,
            tags=tags,
            start_time=datetime.utcnow(),
        )
        self._runs_cache[run_id] = run
        logger.info("Started run", run_id=run_id, experiment_id=experiment_id)
        return run

    def end_run(self, run_id: str, status: str = "completed") -> Run:
        mlflow_status = "FINISHED" if status == "completed" else "FAILED"
        self._client.set_terminated(run_id, status=mlflow_status)
        run = self._runs_cache.get(run_id, Run(id=run_id, experiment_id=""))
        run.status = RunStatus.COMPLETED if status == "completed" else RunStatus.FAILED
        run.end_time = datetime.utcnow()
        logger.info("Ended run", run_id=run_id, status=status)
        return run

    def get_run(self, run_id: str) -> Optional[Run]:
        if run_id in self._runs_cache:
            return self._runs_cache[run_id]
        try:
            mlflow_run = self._client.get_run(run_id)
        except Exception:
            return None
        return Run(
            id=mlflow_run.info.run_id,
            experiment_id=str(mlflow_run.info.experiment_id),
            status=RunStatus.COMPLETED,
            parameters=mlflow_run.data.params,
            tags=dict(mlflow_run.data.tags) if mlflow_run.data.tags else {},
        )

    def log_metric(self, run_id: str, name: str, value: float, step: int = 0) -> None:
        self._client.log_metric(run_id, name, value, step=step)
        if run_id in self._runs_cache:
            self._runs_cache[run_id].log_metric(name, value, step)

    def log_metrics(self, run_id: str, metrics: dict[str, float], step: int = 0) -> None:
        for name, value in metrics.items():
            self.log_metric(run_id, name, value, step)

    def log_param(self, run_id: str, key: str, value: Any) -> None:
        self._client.log_param(run_id, key, str(value))
        if run_id in self._runs_cache:
            self._runs_cache[run_id].log_param(key, value)

    def log_params(self, run_id: str, params: dict[str, Any]) -> None:
        for key, value in params.items():
            self.log_param(run_id, key, value)

    def log_artifact(self, run_id: str, artifact: Artifact) -> None:
        self._client.log_artifact(run_id, artifact.path)
        if run_id in self._runs_cache:
            self._runs_cache[run_id].add_artifact(artifact)

    def get_metric_history(self, run_id: str, metric_name: str) -> list[Metric]:
        history = self._client.get_metric_history(run_id, metric_name)
        return [
            Metric(name=metric_name, value=m.value, step=m.step, timestamp=datetime.fromtimestamp(m.timestamp / 1000))
            for m in history
        ]


# Register with factory
TrackerFactory.register("mlflow", MLflowTracker)
