"""Azure ML Responsible AI Dashboard integration."""

from __future__ import annotations

import logging
import os
from typing import Any, Optional

from azure.ai.ml import MLClient
from azure.identity import DefaultAzureCredential

logger = logging.getLogger(__name__)


class AzureResponsibleAIDashboard:
    """Create and manage Responsible AI dashboards in Azure ML.

    Uses the mlops-workspace to create RAI insights for models,
    integrating fairness, explainability, and error analysis.
    """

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
        return self._client

    def create_rai_insights_job(
        self,
        model_name: str,
        model_version: str,
        test_dataset_name: str,
        target_column: str,
        compute_name: str = "cpu-cluster",
        components: Optional[list[str]] = None,
    ) -> dict[str, Any]:
        """Submit a Responsible AI insights job for a registered model.

        Args:
            model_name: Registered model name in Azure ML.
            model_version: Model version.
            test_dataset_name: Name of the test dataset in Azure ML.
            target_column: Target/label column name.
            compute_name: Compute cluster to run analysis.
            components: RAI components to run. Defaults to all.
        """
        from azure.ai.ml import Input, dsl
        from azure.ai.ml.constants import AssetTypes

        components = components or ["error_analysis", "explanation", "fairness", "causal"]

        model_id = f"azureml:{model_name}:{model_version}"
        dataset_id = f"azureml:{test_dataset_name}:1"

        # Build the RAI pipeline
        rai_config = {
            "model": model_id,
            "dataset": dataset_id,
            "target_column": target_column,
            "components": components,
            "compute": compute_name,
        }

        logger.info(
            "RAI insights job configured: model=%s, components=%s",
            model_id, components,
        )

        return {
            "status": "configured",
            "config": rai_config,
            "note": "Submit via Azure ML Studio or az ml job create for full RAI dashboard",
        }

    def list_rai_insights(self, model_name: Optional[str] = None) -> list[dict[str, Any]]:
        """List existing RAI insight runs."""
        jobs = self.client.jobs.list(max_results=50)
        rai_jobs = []
        for job in jobs:
            tags = dict(job.tags) if job.tags else {}
            if "responsibleai" in tags.get("pipeline", "").lower() or "rai" in (job.display_name or "").lower():
                rai_jobs.append({
                    "job_name": job.name,
                    "display_name": job.display_name,
                    "status": job.status,
                    "tags": tags,
                })
        return rai_jobs

    def generate_fairness_report(
        self,
        predictions: list[Any],
        labels: list[Any],
        sensitive_features: dict[str, list[Any]],
        metric: str = "accuracy",
    ) -> dict[str, Any]:
        """Generate a fairness assessment report (local, no Azure needed).

        Uses the same metrics pattern as Azure Fairness dashboard
        but runs locally for quick assessment.
        """
        from collections import defaultdict

        report = {
            "metric": metric,
            "groups": {},
            "disparities": {},
        }

        for feature_name, feature_values in sensitive_features.items():
            groups = defaultdict(lambda: {"correct": 0, "total": 0})

            for pred, label, group in zip(predictions, labels, feature_values):
                groups[group]["total"] += 1
                if pred == label:
                    groups[group]["correct"] += 1

            group_metrics = {}
            for group, counts in groups.items():
                acc = counts["correct"] / counts["total"] if counts["total"] > 0 else 0
                group_metrics[group] = {
                    "accuracy": round(acc, 4),
                    "count": counts["total"],
                }

            accuracies = [m["accuracy"] for m in group_metrics.values()]
            disparity = max(accuracies) - min(accuracies) if accuracies else 0

            report["groups"][feature_name] = group_metrics
            report["disparities"][feature_name] = {
                "disparity": round(disparity, 4),
                "max_group": max(group_metrics, key=lambda g: group_metrics[g]["accuracy"]),
                "min_group": min(group_metrics, key=lambda g: group_metrics[g]["accuracy"]),
                "fair": disparity < 0.1,  # 10% threshold
            }

        return report

    def verify_connection(self) -> dict[str, Any]:
        """Verify Azure ML workspace connectivity."""
        try:
            ws = self.client.workspaces.get(self._workspace_name)
            return {
                "status": "connected",
                "workspace": ws.name,
                "location": ws.location,
                "resource_group": self._resource_group,
            }
        except Exception as e:
            return {"status": "disconnected", "error": str(e)}
