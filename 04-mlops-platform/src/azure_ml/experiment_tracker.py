"""Azure ML experiment tracking — logs runs, metrics, params, and artifacts."""

from __future__ import annotations

import json
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from azure.ai.ml import MLClient
from azure.ai.ml.entities import Job

from src.config.logging_config import get_logger

logger = get_logger(__name__)


class AzureMLExperimentTracker:
    """Track experiments, runs, metrics, and artifacts in Azure ML."""

    def __init__(self, ml_client: MLClient) -> None:
        self._client = ml_client

    def list_jobs(
        self,
        experiment_name: Optional[str] = None,
        max_results: int = 50,
    ) -> list[dict[str, Any]]:
        """List jobs (runs) from Azure ML, optionally filtered by experiment."""
        jobs = self._client.jobs.list(max_results=max_results)
        results = []
        for job in jobs:
            if experiment_name and job.experiment_name != experiment_name:
                continue
            results.append(self._job_to_dict(job))
        logger.info("listed_azure_ml_jobs", count=len(results), experiment=experiment_name)
        return results

    def get_job(self, job_name: str) -> dict[str, Any]:
        """Get details for a specific job."""
        job = self._client.jobs.get(job_name)
        return self._job_to_dict(job)

    def get_job_metrics(self, job_name: str) -> dict[str, Any]:
        """Fetch logged metrics for a job run."""
        try:
            from azure.ai.ml.entities import Job
            metrics = self._client.jobs.get(job_name)
            # Metrics are available in job outputs and properties
            return {
                "job_name": job_name,
                "status": metrics.status,
                "properties": dict(metrics.properties) if metrics.properties else {},
                "tags": dict(metrics.tags) if metrics.tags else {},
            }
        except Exception as e:
            logger.error("get_job_metrics_failed", job=job_name, error=str(e))
            return {"job_name": job_name, "error": str(e)}

    def create_command_job(
        self,
        experiment_name: str,
        display_name: str,
        command: str,
        environment: str,
        compute: str = "local",
        tags: Optional[dict[str, str]] = None,
        properties: Optional[dict[str, str]] = None,
    ) -> dict[str, Any]:
        """Submit a command job to Azure ML."""
        from azure.ai.ml import command as aml_command

        job = aml_command(
            experiment_name=experiment_name,
            display_name=display_name,
            command=command,
            environment=environment,
            compute=compute,
            tags=tags or {},
            properties=properties or {},
        )
        created = self._client.jobs.create_or_update(job)
        logger.info(
            "azure_ml_job_created",
            job_name=created.name,
            experiment=experiment_name,
            compute=compute,
        )
        return self._job_to_dict(created)

    def cancel_job(self, job_name: str) -> bool:
        """Cancel a running job."""
        try:
            self._client.jobs.cancel(job_name)
            logger.info("azure_ml_job_cancelled", job=job_name)
            return True
        except Exception as e:
            logger.error("cancel_job_failed", job=job_name, error=str(e))
            return False

    def download_job_artifacts(self, job_name: str, output_dir: str) -> str:
        """Download artifacts from a completed job."""
        self._client.jobs.download(job_name, download_path=output_dir)
        logger.info("artifacts_downloaded", job=job_name, output=output_dir)
        return output_dir

    @staticmethod
    def _job_to_dict(job: Any) -> dict[str, Any]:
        """Convert an Azure ML Job object to a plain dict."""
        return {
            "name": job.name,
            "display_name": getattr(job, "display_name", None),
            "experiment_name": getattr(job, "experiment_name", None),
            "status": getattr(job, "status", None),
            "type": getattr(job, "type", None),
            "compute": getattr(job, "compute", None),
            "creation_context": {
                "created_at": str(getattr(job.creation_context, "created_at", ""))
                if hasattr(job, "creation_context") and job.creation_context
                else None,
            },
            "tags": dict(job.tags) if job.tags else {},
            "properties": dict(job.properties) if job.properties else {},
        }
