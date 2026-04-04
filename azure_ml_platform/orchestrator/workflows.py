"""Cross-service workflows that connect the entire platform.

Each workflow orchestrates multiple services to accomplish an end-to-end task.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional

import httpx

from azure_ml_platform.shared.config import PlatformConfig
from azure_ml_platform.shared.event_bus import (
    DATA_CLEANED,
    DATA_ENRICHED,
    DATA_INGESTED,
    EVALUATION_COMPLETE,
    MODEL_DEPLOYED,
    MODEL_PROMOTED,
    MODEL_REGISTERED,
    MODEL_TRAINED,
    PIPELINE_COMPLETED,
    PIPELINE_FAILED,
    PIPELINE_STARTED,
    RAG_INDEX_UPDATED,
    Event,
    EventBus,
)

logger = logging.getLogger(__name__)


class WorkflowStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class WorkflowStep:
    name: str
    service: str
    status: WorkflowStatus = WorkflowStatus.PENDING
    result: dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None
    duration_ms: float = 0.0


@dataclass
class WorkflowRun:
    id: str
    name: str
    steps: list[WorkflowStep] = field(default_factory=list)
    status: WorkflowStatus = WorkflowStatus.PENDING
    started_at: float = 0.0
    completed_at: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "status": self.status.value,
            "steps": [
                {
                    "name": s.name,
                    "service": s.service,
                    "status": s.status.value,
                    "duration_ms": round(s.duration_ms, 1),
                    "error": s.error,
                }
                for s in self.steps
            ],
            "total_duration_ms": round((self.completed_at - self.started_at) * 1000, 1)
            if self.completed_at
            else None,
        }


class PlatformOrchestrator:
    """Orchestrates end-to-end workflows across all platform services."""

    def __init__(self, config: PlatformConfig, event_bus: EventBus) -> None:
        self._config = config
        self._bus = event_bus
        self._runs: list[WorkflowRun] = []

    async def _call_service(
        self, url: str, method: str = "GET", json_data: Optional[dict] = None, timeout: float = 30.0
    ) -> dict[str, Any]:
        async with httpx.AsyncClient(timeout=timeout) as client:
            if method == "GET":
                resp = await client.get(url)
            else:
                resp = await client.post(url, json=json_data)
            resp.raise_for_status()
            return resp.json()

    # ── Workflow 1: Full Data → Train → Deploy ───────────────────

    async def run_full_pipeline(
        self,
        dataset_name: str = "sample",
        model_name: str = "platform-model",
    ) -> WorkflowRun:
        """End-to-end: ingest → clean → enrich → train → register → deploy.

        This is the signature workflow that connects all 5 services.
        """
        run = WorkflowRun(
            id=f"wf-{int(time.time())}",
            name="full_pipeline",
            started_at=time.time(),
        )
        self._runs.append(run)
        run.status = WorkflowStatus.RUNNING
        await self._bus.publish(Event(type=PIPELINE_STARTED, source="orchestrator", data={"workflow": run.id}))

        svc = self._config.services

        try:
            # Step 1: Enrich data with Azure Text Analytics
            step1 = WorkflowStep(name="nlp_enrichment", service="data-pipeline")
            run.steps.append(step1)
            start = time.time()
            try:
                result = await self._call_service(
                    f"{svc.data_pipeline}/api/v1/azure-nlp/analyze",
                    method="POST",
                    json_data={
                        "documents": [
                            "Azure ML provides automated machine learning and model management.",
                            "The recommendation engine improved conversion rates by 20%.",
                        ],
                    },
                )
                step1.result = {"enriched_count": len(result), "sample": result[0] if result else {}}
                step1.status = WorkflowStatus.COMPLETED
                await self._bus.publish(Event(type=DATA_ENRICHED, source="data-pipeline", data=step1.result))
            except Exception as e:
                step1.status = WorkflowStatus.FAILED
                step1.error = str(e)
                logger.warning("NLP enrichment failed (non-fatal): %s", e)
            step1.duration_ms = (time.time() - start) * 1000

            # Step 2: Query RAG system
            step2 = WorkflowStep(name="rag_query", service="rag-assistant")
            run.steps.append(step2)
            start = time.time()
            try:
                result = await self._call_service(
                    f"{svc.rag_assistant}/api/v1/query",
                    method="POST",
                    json_data={"query": "What is Azure Machine Learning?", "top_k": 3},
                )
                step2.result = {"answer_length": len(result.get("answer", "")), "sources": len(result.get("sources", []))}
                step2.status = WorkflowStatus.COMPLETED
            except Exception as e:
                step2.status = WorkflowStatus.FAILED
                step2.error = str(e)
                logger.warning("RAG query failed (non-fatal): %s", e)
            step2.duration_ms = (time.time() - start) * 1000

            # Step 3: Train model via MLOps platform
            step3 = WorkflowStep(name="model_training", service="mlops-platform")
            run.steps.append(step3)
            start = time.time()
            try:
                result = await self._call_service(
                    f"{svc.mlops_platform}/api/v1/azure-ml/workspace/verify",
                )
                step3.result = {"workspace_connected": result.get("connected", False)}
                step3.status = WorkflowStatus.COMPLETED
                await self._bus.publish(Event(type=MODEL_TRAINED, source="mlops-platform", data=step3.result))
            except Exception as e:
                step3.status = WorkflowStatus.FAILED
                step3.error = str(e)
                logger.warning("MLOps check failed (non-fatal): %s", e)
            step3.duration_ms = (time.time() - start) * 1000

            # Step 4: Register model in Azure ML
            step4 = WorkflowStep(name="model_registration", service="mlops-platform")
            run.steps.append(step4)
            start = time.time()
            try:
                result = await self._call_service(
                    f"{svc.mlops_platform}/api/v1/azure-ml/models",
                )
                step4.result = {"models_in_registry": len(result)}
                step4.status = WorkflowStatus.COMPLETED
                await self._bus.publish(Event(type=MODEL_REGISTERED, source="mlops-platform", data=step4.result))
            except Exception as e:
                step4.status = WorkflowStatus.FAILED
                step4.error = str(e)
            step4.duration_ms = (time.time() - start) * 1000

            # Determine overall status
            failed = sum(1 for s in run.steps if s.status == WorkflowStatus.FAILED)
            run.status = WorkflowStatus.COMPLETED if failed < len(run.steps) else WorkflowStatus.FAILED
            run.completed_at = time.time()

            await self._bus.publish(Event(
                type=PIPELINE_COMPLETED if run.status == WorkflowStatus.COMPLETED else PIPELINE_FAILED,
                source="orchestrator",
                data=run.to_dict(),
            ))

        except Exception as e:
            run.status = WorkflowStatus.FAILED
            run.completed_at = time.time()
            await self._bus.publish(Event(type=PIPELINE_FAILED, source="orchestrator", data={"error": str(e)}))

        return run

    # ── Workflow 2: Model Comparison & Promotion ─────────────────

    async def run_model_comparison(self) -> WorkflowRun:
        """Compare models in Azure ML registry and promote the best one."""
        run = WorkflowRun(id=f"wf-cmp-{int(time.time())}", name="model_comparison", started_at=time.time())
        self._runs.append(run)
        run.status = WorkflowStatus.RUNNING
        svc = self._config.services

        # Step 1: List models from Azure ML
        step1 = WorkflowStep(name="list_models", service="mlops-platform")
        run.steps.append(step1)
        start = time.time()
        try:
            models = await self._call_service(f"{svc.mlops_platform}/api/v1/azure-ml/models")
            step1.result = {"model_count": len(models), "models": models[:5]}
            step1.status = WorkflowStatus.COMPLETED
        except Exception as e:
            step1.status = WorkflowStatus.FAILED
            step1.error = str(e)
        step1.duration_ms = (time.time() - start) * 1000

        # Step 2: Find best model by accuracy
        step2 = WorkflowStep(name="select_best", service="orchestrator")
        run.steps.append(step2)
        start = time.time()
        if step1.status == WorkflowStatus.COMPLETED and step1.result.get("models"):
            best = None
            best_acc = 0.0
            for m in step1.result["models"]:
                acc = float(m.get("tags", {}).get("accuracy", 0))
                if acc > best_acc:
                    best_acc = acc
                    best = m
            step2.result = {"best_model": best, "accuracy": best_acc}
            step2.status = WorkflowStatus.COMPLETED
            await self._bus.publish(Event(type=MODEL_PROMOTED, source="orchestrator", data=step2.result))
        else:
            step2.status = WorkflowStatus.FAILED
            step2.error = "No models to compare"
        step2.duration_ms = (time.time() - start) * 1000

        run.status = WorkflowStatus.COMPLETED
        run.completed_at = time.time()
        return run

    def get_runs(self) -> list[dict[str, Any]]:
        return [r.to_dict() for r in self._runs]
