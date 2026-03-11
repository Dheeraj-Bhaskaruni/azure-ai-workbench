"""Azure Text Analytics — PII detection and language analysis for Responsible AI.

Reuses the text-analytics-svc resource from ai-batch-rg.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Optional

logger = logging.getLogger(__name__)


class AzureTextAnalyticsPII:
    """Azure Text Analytics for PII detection and redaction.

    Uses the text-analytics-svc (Language service) in ai-batch-rg.
    """

    def __init__(
        self,
        endpoint: Optional[str] = None,
        api_key: Optional[str] = None,
    ) -> None:
        self._endpoint = endpoint or os.getenv("AZURE_TEXT_ANALYTICS_ENDPOINT")
        self._api_key = api_key or os.getenv("AZURE_TEXT_ANALYTICS_KEY")
        self._client = None

    def _get_client(self):
        if self._client is None:
            from azure.ai.textanalytics import TextAnalyticsClient
            from azure.core.credentials import AzureKeyCredential

            if not self._endpoint or not self._api_key:
                raise ValueError(
                    "Azure Text Analytics not configured. "
                    "Set AZURE_TEXT_ANALYTICS_ENDPOINT and AZURE_TEXT_ANALYTICS_KEY"
                )
            self._client = TextAnalyticsClient(
                endpoint=self._endpoint,
                credential=AzureKeyCredential(self._api_key),
            )
            logger.info("Azure Text Analytics PII client initialized: %s", self._endpoint)
        return self._client

    def detect_pii(self, documents: list[str], language: str = "en") -> list[dict[str, Any]]:
        """Detect PII entities in documents.

        Returns redacted text and list of PII entities found.
        """
        client = self._get_client()
        response = client.recognize_pii_entities(
            documents=[{"id": str(i), "text": doc, "language": language} for i, doc in enumerate(documents)]
        )

        results = []
        for doc in response:
            if doc.is_error:
                results.append({"error": doc.error.message, "id": doc.id})
                continue
            results.append({
                "id": doc.id,
                "redacted_text": doc.redacted_text,
                "entities": [
                    {
                        "text": e.text,
                        "category": e.category,
                        "subcategory": e.subcategory,
                        "confidence": e.confidence_score,
                        "offset": e.offset,
                        "length": e.length,
                    }
                    for e in doc.entities
                ],
                "pii_count": len(doc.entities),
                "categories_found": list(set(e.category for e in doc.entities)),
            })
        return results

    def scan_for_memorization(
        self,
        model_outputs: list[str],
        training_data_samples: list[str],
        language: str = "en",
    ) -> dict[str, Any]:
        """Scan model outputs for PII that might indicate training data memorization.

        Compares PII found in model outputs against PII in training data
        to detect potential memorization of sensitive information.
        """
        output_pii = self.detect_pii(model_outputs, language)
        training_pii = self.detect_pii(training_data_samples, language)

        # Collect all PII texts from training data
        training_pii_texts = set()
        for doc in training_pii:
            for entity in doc.get("entities", []):
                training_pii_texts.add(entity["text"].lower())

        # Check if any model output PII matches training data PII
        memorized = []
        for i, doc in enumerate(output_pii):
            for entity in doc.get("entities", []):
                if entity["text"].lower() in training_pii_texts:
                    memorized.append({
                        "output_index": i,
                        "pii_text": entity["text"],
                        "category": entity["category"],
                        "confidence": entity["confidence"],
                    })

        return {
            "total_outputs_scanned": len(model_outputs),
            "total_pii_in_outputs": sum(doc.get("pii_count", 0) for doc in output_pii),
            "potential_memorization": memorized,
            "memorization_count": len(memorized),
            "risk_level": "high" if len(memorized) > 0 else "low",
        }

    def analyze_bias_in_text(self, documents: list[str], language: str = "en") -> list[dict[str, Any]]:
        """Detect demographic PII categories that may indicate bias exposure.

        Identifies mentions of demographic categories (age, ethnicity, etc.)
        in model outputs that could indicate biased generation.
        """
        results = self.detect_pii(documents, language)
        demographic_categories = {"Age", "Ethnicity", "Gender", "NationalIdentity", "PoliticalOpinion", "Religion"}

        bias_indicators = []
        for doc in results:
            demographic_entities = [
                e for e in doc.get("entities", [])
                if e["category"] in demographic_categories
            ]
            if demographic_entities:
                bias_indicators.append({
                    "id": doc.get("id"),
                    "demographic_mentions": demographic_entities,
                    "count": len(demographic_entities),
                })

        return bias_indicators
