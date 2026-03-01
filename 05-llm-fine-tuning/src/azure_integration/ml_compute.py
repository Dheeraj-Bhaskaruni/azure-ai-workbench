"""Azure ML Compute for submitting fine-tuning jobs to GPU clusters."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Optional

from azure.ai.ml import MLClient, command, Input
from azure.ai.ml.entities import AmlCompute, Environment
from azure.identity import DefaultAzureCredential

logger = logging.getLogger(__name__)


class AzureMLTrainingManager:
    """Submit and manage fine-tuning jobs on Azure ML Compute.

    Uses the mlops-workspace in ai-batch-rg.
    """

    DEFAULT_GPU_VMS = {
        "small": "Standard_NC6s_v3",        # 1x V100 16GB
        "medium": "Standard_NC24ads_A100_v4", # 1x A100 80GB
        "large": "Standard_ND96asr_v4",      # 8x A100 40GB
    }

    def __init__(
        self,
        subscription_id: Optional[str] = None,
        resource_group: Optional[str] = None,
        workspace_name: Optional[str] = None,
        credential: Optional[object] = None,
    ) -> None:
        self._subscription_id = subscription_id or os.getenv("AZURE_ML_SUBSCRIPTION_ID")
        self._resource_group = resource_group or os.getenv("AZURE_ML_RESOURCE_GROUP", "ai-batch-rg")
        self._workspace_name = workspace_name or os.getenv("AZURE_ML_WORKSPACE_NAME", "mlops-workspace")
        self._credential = credential or DefaultAzureCredential()
        self._client: Optional[MLClient] = None

    @property
    def client(self) -> MLClient:
        if self._client is None:
            self._client = MLClient(
                credential=self._credential,
                subscription_id=self._subscription_id,
                resource_group_name=self._resource_group,
                workspace_name=self._workspace_name,
            )
            logger.info("Azure ML client connected: %s", self._workspace_name)
        return self._client

    def get_or_create_compute(
        self,
        name: str = "gpu-finetune",
        vm_size: str = "Standard_NC6s_v3",
        min_instances: int = 0,
        max_instances: int = 1,
        idle_seconds_before_scaledown: int = 600,
    ) -> dict[str, Any]:
        """Create or get an Azure ML compute cluster for fine-tuning."""
        try:
            compute = self.client.compute.get(name)
            logger.info("Compute cluster exists: %s (%s)", name, compute.size)
            return {
                "name": compute.name,
                "vm_size": compute.size,
                "state": compute.provisioning_state,
                "min_instances": compute.min_instances,
                "max_instances": compute.max_instances,
            }
        except Exception:
            pass

        cluster = AmlCompute(
            name=name,
            size=vm_size,
            min_instances=min_instances,
            max_instances=max_instances,
            idle_time_before_scale_down=idle_seconds_before_scaledown,
        )

        self.client.compute.begin_create_or_update(cluster).result()
        logger.info("Created compute cluster: %s (%s)", name, vm_size)
        return {
            "name": name,
            "vm_size": vm_size,
            "state": "Succeeded",
            "min_instances": min_instances,
            "max_instances": max_instances,
        }

    def submit_training_job(
        self,
        config_path: str,
        compute_name: str = "gpu-finetune",
        experiment_name: str = "llm-fine-tuning",
        display_name: Optional[str] = None,
        environment_image: str = "mcr.microsoft.com/azureml/curated/acft-hf-nlp-gpu:latest",
    ) -> dict[str, Any]:
        """Submit a fine-tuning job to Azure ML.

        Args:
            config_path: Path to the training YAML config.
            compute_name: Name of the compute cluster.
            experiment_name: Azure ML experiment name.
            display_name: Display name for the run.
            environment_image: Docker image for the training environment.
        """
        env = Environment(
            name="llm-finetune-env",
            image=environment_image,
            conda_file=None,
        )

        job = command(
            code=".",
            command=f"pip install -e . && llm-finetune train --config {config_path}",
            environment=env,
            compute=compute_name,
            experiment_name=experiment_name,
            display_name=display_name or f"finetune-{Path(config_path).stem}",
        )

        submitted = self.client.jobs.create_or_update(job)
        logger.info("Training job submitted: %s (%s)", submitted.name, submitted.status)
        return {
            "job_name": submitted.name,
            "status": submitted.status,
            "experiment": experiment_name,
            "compute": compute_name,
            "studio_url": submitted.studio_url,
        }

    def get_job_status(self, job_name: str) -> dict[str, Any]:
        """Check the status of a training job."""
        job = self.client.jobs.get(job_name)
        return {
            "job_name": job.name,
            "status": job.status,
            "display_name": job.display_name,
            "start_time": str(job.creation_context.created_at) if job.creation_context else None,
            "studio_url": job.studio_url,
        }

    def download_outputs(self, job_name: str, output_dir: str = "./outputs") -> str:
        """Download trained model artifacts from a completed job."""
        self.client.jobs.download(
            name=job_name,
            download_path=output_dir,
            output_name="default",
        )
        logger.info("Downloaded outputs for %s to %s", job_name, output_dir)
        return output_dir

    def list_jobs(self, experiment_name: Optional[str] = None, max_results: int = 20) -> list[dict[str, Any]]:
        """List recent training jobs."""
        jobs = self.client.jobs.list(max_results=max_results)
        results = []
        for j in jobs:
            if experiment_name and j.experiment_name != experiment_name:
                continue
            results.append({
                "job_name": j.name,
                "status": j.status,
                "experiment": j.experiment_name,
                "display_name": j.display_name,
            })
        return results

    def list_compute(self) -> list[dict[str, Any]]:
        """List available compute clusters."""
        computes = self.client.compute.list()
        return [
            {
                "name": c.name,
                "vm_size": getattr(c, "size", None),
                "state": c.provisioning_state,
                "type": type(c).__name__,
            }
            for c in computes
        ]
