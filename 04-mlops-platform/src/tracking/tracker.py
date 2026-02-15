"""
Abstract experiment tracker interface.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from contextlib import contextmanager
from typing import Any, Generator, Optional

from src.tracking.models import Artifact, Experiment, Metric, Run


class ExperimentTracker(ABC):
    """Abstract base class for experiment tracking backends."""

    @abstractmethod
    def create_experiment(self, name: str, description: str = "", tags: dict[str, str] | None = None) -> Experiment:
        """Create a new experiment."""
        ...

    @abstractmethod
    def get_experiment(self, experiment_id: str) -> Optional[Experiment]:
        """Retrieve an experiment by ID."""
        ...

    @abstractmethod
    def list_experiments(self, tags: dict[str, str] | None = None) -> list[Experiment]:
        """List experiments, optionally filtered by tags."""
        ...

    @abstractmethod
    def delete_experiment(self, experiment_id: str) -> bool:
        """Delete an experiment and all its runs."""
        ...

    @abstractmethod
    def start_run(self, experiment_id: str, run_name: str = "", tags: dict[str, str] | None = None) -> Run:
        """Start a new run within an experiment."""
        ...

    @abstractmethod
    def end_run(self, run_id: str, status: str = "completed") -> Run:
        """End a run, setting its final status."""
        ...

    @abstractmethod
    def get_run(self, run_id: str) -> Optional[Run]:
        """Retrieve a run by ID."""
        ...

    @abstractmethod
    def log_metric(self, run_id: str, name: str, value: float, step: int = 0) -> None:
        """Log a single metric value."""
        ...

    @abstractmethod
    def log_metrics(self, run_id: str, metrics: dict[str, float], step: int = 0) -> None:
        """Log multiple metrics at once."""
        ...

    @abstractmethod
    def log_param(self, run_id: str, key: str, value: Any) -> None:
        """Log a single parameter."""
        ...

    @abstractmethod
    def log_params(self, run_id: str, params: dict[str, Any]) -> None:
        """Log multiple parameters at once."""
        ...

    @abstractmethod
    def log_artifact(self, run_id: str, artifact: Artifact) -> None:
        """Log an artifact to the run."""
        ...

    @abstractmethod
    def get_metric_history(self, run_id: str, metric_name: str) -> list[Metric]:
        """Get full history of a metric for a run."""
        ...

    @contextmanager
    def managed_run(
        self,
        experiment_id: str,
        run_name: str = "",
        tags: dict[str, str] | None = None,
    ) -> Generator[Run, None, None]:
        """Context manager that automatically starts and ends a run."""
        run = self.start_run(experiment_id, run_name, tags)
        try:
            yield run
            self.end_run(run.id, status="completed")
        except Exception as exc:
            self.end_run(run.id, status="failed")
            raise


class TrackerFactory:
    """Factory for creating tracker instances by backend name."""

    _registry: dict[str, type[ExperimentTracker]] = {}

    @classmethod
    def register(cls, name: str, tracker_cls: type[ExperimentTracker]) -> None:
        cls._registry[name] = tracker_cls

    @classmethod
    def create(cls, name: str, **kwargs: Any) -> ExperimentTracker:
        if name not in cls._registry:
            raise ValueError(f"Unknown tracker backend: {name}. Available: {list(cls._registry.keys())}")
        return cls._registry[name](**kwargs)

    @classmethod
    def available(cls) -> list[str]:
        return list(cls._registry.keys())
