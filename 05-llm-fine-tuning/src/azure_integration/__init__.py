"""Azure integration for LLM Fine-Tuning Pipeline.

Provides Azure OpenAI (GPT-4o judge), Azure ML Compute (GPU training),
and Azure ML Model Registry (model versioning and deployment).
"""

from src.azure_integration.openai_client import AzureLLMClient, AzureLLMJudge
from src.azure_integration.ml_compute import AzureMLTrainingManager
from src.azure_integration.model_registry import AzureModelRegistry

__all__ = [
    "AzureLLMClient",
    "AzureLLMJudge",
    "AzureMLTrainingManager",
    "AzureModelRegistry",
]
