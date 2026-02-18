"""Azure ML Pipeline runner — submit training pipelines to Azure ML compute."""

from __future__ import annotations

from typing import Any, Optional

from azure.ai.ml import MLClient, Input, Output, command, dsl
from azure.ai.ml.entities import AmlCompute, Environment

from src.config.logging_config import get_logger

logger = get_logger(__name__)


class AzureMLPipelineRunner:
    """Builds and submits Azure ML Pipelines for training workflows."""

    def __init__(self, ml_client: MLClient) -> None:
        self._client = ml_client

    def ensure_compute(
        self,
        name: str = "cpu-cluster",
        vm_size: str = "Standard_DS3_v2",
        min_instances: int = 0,
        max_instances: int = 2,
        tier: str = "low_priority",
    ) -> dict[str, Any]:
        """Create or get a compute cluster."""
        try:
            compute = self._client.compute.get(name)
            logger.info("compute_exists", name=name, vm_size=compute.size)
            return {"name": name, "size": compute.size, "state": compute.provisioning_state}
        except Exception:
            compute = AmlCompute(
                name=name,
                size=vm_size,
                min_instances=min_instances,
                max_instances=max_instances,
                tier=tier,
            )
            result = self._client.compute.begin_create_or_update(compute).result()
            logger.info("compute_created", name=name, vm_size=vm_size)
            return {"name": name, "size": vm_size, "state": "created"}

    def create_environment(
        self,
        name: str,
        image: str = "mcr.microsoft.com/azureml/openmpi4.1.0-ubuntu20.04",
        conda_file: Optional[str] = None,
        pip_packages: Optional[list[str]] = None,
        version: str = "1",
    ) -> dict[str, Any]:
        """Create or update a custom environment."""
        env = Environment(
            name=name,
            version=version,
            image=image,
        )
        if conda_file:
            env.conda_file = conda_file
        elif pip_packages:
            import tempfile
            import yaml
            from pathlib import Path

            conda_env = {
                "name": name,
                "channels": ["defaults", "conda-forge"],
                "dependencies": [
                    f"python=3.10",
                    "pip",
                    {"pip": pip_packages},
                ],
            }
            with tempfile.NamedTemporaryFile(mode="w", suffix=".yml", delete=False) as f:
                yaml.dump(conda_env, f)
                env.conda_file = f.name

        result = self._client.environments.create_or_update(env)
        logger.info("environment_created", name=name, version=version)
        return {"name": result.name, "version": result.version}

    def submit_training_job(
        self,
        experiment_name: str,
        display_name: str,
        command_str: str,
        environment_name: str,
        environment_version: str = "1",
        compute_name: str = "cpu-cluster",
        inputs: Optional[dict[str, str]] = None,
        tags: Optional[dict[str, str]] = None,
    ) -> dict[str, Any]:
        """Submit a single-step training job."""
        env_id = f"azureml:{environment_name}:{environment_version}"

        job = command(
            experiment_name=experiment_name,
            display_name=display_name,
            command=command_str,
            environment=env_id,
            compute=compute_name,
            tags=tags or {},
        )

        result = self._client.jobs.create_or_update(job)
        logger.info(
            "training_job_submitted",
            job=result.name,
            experiment=experiment_name,
            compute=compute_name,
        )
        return {
            "name": result.name,
            "display_name": display_name,
            "experiment_name": experiment_name,
            "status": result.status,
            "studio_url": result.studio_url if hasattr(result, "studio_url") else None,
        }

    def submit_pipeline(
        self,
        experiment_name: str,
        pipeline_func: Any,
        compute_name: str = "cpu-cluster",
        tags: Optional[dict[str, str]] = None,
    ) -> dict[str, Any]:
        """Submit a DSL-defined pipeline."""
        pipeline_job = pipeline_func()
        pipeline_job.settings.default_compute = compute_name
        if tags:
            pipeline_job.tags = tags

        result = self._client.jobs.create_or_update(
            pipeline_job,
            experiment_name=experiment_name,
        )
        logger.info("pipeline_submitted", job=result.name, experiment=experiment_name)
        return {
            "name": result.name,
            "experiment_name": experiment_name,
            "status": result.status,
            "studio_url": result.studio_url if hasattr(result, "studio_url") else None,
        }

    def get_job_status(self, job_name: str) -> dict[str, Any]:
        """Check the status of a submitted job."""
        job = self._client.jobs.get(job_name)
        return {
            "name": job.name,
            "status": job.status,
            "display_name": getattr(job, "display_name", None),
            "experiment_name": getattr(job, "experiment_name", None),
        }

    def stream_job_logs(self, job_name: str) -> None:
        """Stream job logs to console (blocking)."""
        self._client.jobs.stream(job_name)

    def list_computes(self) -> list[dict[str, Any]]:
        """List all compute resources in the workspace."""
        computes = self._client.compute.list()
        return [
            {
                "name": c.name,
                "type": type(c).__name__,
                "size": getattr(c, "size", None),
                "state": getattr(c, "provisioning_state", None),
            }
            for c in computes
        ]
