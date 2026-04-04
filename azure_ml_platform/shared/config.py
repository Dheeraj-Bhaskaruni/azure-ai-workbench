"""Shared platform configuration — single source of truth for all services."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class AzureConfig:
    """Azure resource configuration shared across all services."""

    subscription_id: str = "cfe26bcb-b5e0-4062-be53-acdf0661a278"
    resource_group: str = "ai-batch-rg"
    location: str = "southcentralus"
    tenant_id: str = "ccb6deed-bd29-4b38-8979-d72780f62d3b"

    # Azure ML
    ml_workspace: str = "mlops-workspace"

    # Azure OpenAI
    openai_endpoint: str = "https://southcentralus.api.cognitive.microsoft.com/"
    openai_key: str = ""
    openai_model: str = "gpt-4o"

    # Azure Text Analytics
    text_analytics_endpoint: str = "https://southcentralus.api.cognitive.microsoft.com/"
    text_analytics_key: str = ""

    @classmethod
    def from_env(cls) -> "AzureConfig":
        return cls(
            subscription_id=os.getenv("AZURE_SUBSCRIPTION_ID", cls.subscription_id),
            resource_group=os.getenv("AZURE_RESOURCE_GROUP", cls.resource_group),
            location=os.getenv("AZURE_LOCATION", cls.location),
            ml_workspace=os.getenv("AZURE_ML_WORKSPACE_NAME", cls.ml_workspace),
            openai_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT", cls.openai_endpoint),
            openai_key=os.getenv("OPENAI_API_KEY", ""),
            openai_model=os.getenv("OPENAI_MODEL", cls.openai_model),
            text_analytics_endpoint=os.getenv("AZURE_TEXT_ANALYTICS_ENDPOINT", cls.text_analytics_endpoint),
            text_analytics_key=os.getenv("AZURE_TEXT_ANALYTICS_KEY", ""),
        )


@dataclass
class ServiceEndpoints:
    """Endpoints for each microservice in the platform."""

    data_pipeline: str = "http://localhost:8001"
    rag_assistant: str = "http://localhost:8080"
    mlops_platform: str = "http://localhost:8002"
    model_serving: str = "http://localhost:8003"
    batch_inference: str = "http://localhost:8004"
    gateway: str = "http://localhost:9000"

    @classmethod
    def from_env(cls) -> "ServiceEndpoints":
        return cls(
            data_pipeline=os.getenv("DATA_PIPELINE_URL", cls.data_pipeline),
            rag_assistant=os.getenv("RAG_ASSISTANT_URL", cls.rag_assistant),
            mlops_platform=os.getenv("MLOPS_PLATFORM_URL", cls.mlops_platform),
            model_serving=os.getenv("MODEL_SERVING_URL", cls.model_serving),
            batch_inference=os.getenv("BATCH_INFERENCE_URL", cls.batch_inference),
            gateway=os.getenv("GATEWAY_URL", cls.gateway),
        )


@dataclass
class PlatformConfig:
    """Root platform configuration."""

    name: str = "Azure ML Platform"
    version: str = "1.0.0"
    azure: AzureConfig = field(default_factory=AzureConfig.from_env)
    services: ServiceEndpoints = field(default_factory=ServiceEndpoints.from_env)

    # Shared infra
    redis_url: str = os.getenv("REDIS_URL", "redis://localhost:6379/0")
    postgres_url: str = os.getenv("POSTGRES_URL", "postgresql://mlops:mlops@localhost:5432/mlops")

    # Project paths
    root_dir: Path = Path(__file__).resolve().parent.parent.parent

    @property
    def data_pipeline_dir(self) -> Path:
        return self.root_dir / "01-llm-data-pipeline"

    @property
    def rag_assistant_dir(self) -> Path:
        return self.root_dir / "02-rag-product-assistant"

    @property
    def model_serving_dir(self) -> Path:
        return self.root_dir / "03-model-optimization-serving"

    @property
    def mlops_platform_dir(self) -> Path:
        return self.root_dir / "04-mlops-platform"
