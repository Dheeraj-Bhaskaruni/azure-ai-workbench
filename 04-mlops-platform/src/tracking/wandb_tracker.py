"""
Weights & Biases-backed experiment tracker implementation.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Optional

from src.config.logging_config import get_logger
from src.tracking.models import (
    Artifact,
    Experiment,
    Metric,
    MetricHistory,
    Run,
    RunStatus,
)
from src.tracking.tracker import ExperimentTracker, TrackerFactory

logger = get_logger(__name__)


class WandbTracker(ExperimentTracker):
    """
    Experiment tracker backed by Weights & Biases.
    """

    def __init__(self, project: str = "mlops-platform", entity: str | None = None, api_key: str | None = None):
        try:
            import wandb
        except ImportError:
            raise ImportError("wandb is required: pip install wandb")

        self._wandb = wandb
        self._project = project
        self._entity = entity
        if api_key:
            wandb.login(key=api_key)
        self._api = wandb.Api()
        self._experiments: dict[str, Experiment] = {}
        self._active_runs: dict[str, Any] = {}  # run_id -> wandb.Run
        self._run_models: dict[str, Run] = {}
        logger.info("W&B tracker initialized", project=project, entity=entity)

    def create_experiment(self, name: str, description: str = "", tags: dict[str, str] | None = None) -> Experiment:
        experiment = Experiment(name=name, description=description, tags=tags or {})
        self._experiments[experiment.id] = experiment
        logger.info("Created experiment", experiment_id=experiment.id, name=name)
        return experiment

    def get_experiment(self, experiment_id: str) -> Optional[Experiment]:
        return self._experiments.get(experiment_id)

    def list_experiments(self, tags: dict[str, str] | None = None) -> list[Experiment]:
        results = list(self._experiments.values())
        if tags:
            results = [
                e for e in results
                if all(e.tags.get(k) == v for k, v in tags.items())
            ]
        return results

    def delete_experiment(self, experiment_id: str) -> bool:
        if experiment_id in self._experiments:
            del self._experiments[experiment_id]
            return True
        return False

    def start_run(self, experiment_id: str, run_name: str = "", tags: dict[str, str] | None = None) -> Run:
        tags = tags or {}
        experiment = self._experiments.get(experiment_id)
        group = experiment.name if experiment else None

        wandb_run = self._wandb.init(
            project=self._project,
            entity=self._entity,
            name=run_name or None,
            group=group,
            tags=list(tags.values()),
            reinit=True,
        )

        run = Run(
            id=wandb_run.id,
            experiment_id=experiment_id,
            name=run_name,
            status=RunStatus.RUNNING,
            tags=tags,
            start_time=datetime.utcnow(),
        )
        self._active_runs[run.id] = wandb_run
        self._run_models[run.id] = run

        if experiment:
            experiment.runs.append(run)

        logger.info("Started W&B run", run_id=run.id, experiment_id=experiment_id)
        return run

    def end_run(self, run_id: str, status: str = "completed") -> Run:
        run = self._run_models.get(run_id, Run(id=run_id, experiment_id=""))
        run.status = RunStatus.COMPLETED if status == "completed" else RunStatus.FAILED
        run.end_time = datetime.utcnow()

        wandb_run = self._active_runs.pop(run_id, None)
        if wandb_run:
            wandb_run.finish()

        logger.info("Ended W&B run", run_id=run_id, status=status)
        return run

    def get_run(self, run_id: str) -> Optional[Run]:
        return self._run_models.get(run_id)

    def log_metric(self, run_id: str, name: str, value: float, step: int = 0) -> None:
        wandb_run = self._active_runs.get(run_id)
        if wandb_run:
            wandb_run.log({name: value}, step=step)
        if run_id in self._run_models:
            self._run_models[run_id].log_metric(name, value, step)

    def log_metrics(self, run_id: str, metrics: dict[str, float], step: int = 0) -> None:
        wandb_run = self._active_runs.get(run_id)
        if wandb_run:
            wandb_run.log(metrics, step=step)
        if run_id in self._run_models:
            for name, value in metrics.items():
                self._run_models[run_id].log_metric(name, value, step)

    def log_param(self, run_id: str, key: str, value: Any) -> None:
        wandb_run = self._active_runs.get(run_id)
        if wandb_run:
            wandb_run.config.update({key: value})
        if run_id in self._run_models:
            self._run_models[run_id].log_param(key, value)

    def log_params(self, run_id: str, params: dict[str, Any]) -> None:
        wandb_run = self._active_runs.get(run_id)
        if wandb_run:
            wandb_run.config.update(params)
        if run_id in self._run_models:
            self._run_models[run_id].log_params(params)

    def log_artifact(self, run_id: str, artifact: Artifact) -> None:
        wandb_run = self._active_runs.get(run_id)
        if wandb_run:
            art = self._wandb.Artifact(name=artifact.name, type=artifact.artifact_type.value)
            art.add_file(artifact.path)
            wandb_run.log_artifact(art)
        if run_id in self._run_models:
            self._run_models[run_id].add_artifact(artifact)

    def get_metric_history(self, run_id: str, metric_name: str) -> list[Metric]:
        run = self._run_models.get(run_id)
        if not run or metric_name not in run.metrics:
            return []
        history = run.metrics[metric_name]
        return [
            Metric(name=metric_name, value=v, step=s, timestamp=t)
            for v, s, t in zip(history.values, history.steps, history.timestamps)
        ]


# Register with factory
TrackerFactory.register("wandb", WandbTracker)
