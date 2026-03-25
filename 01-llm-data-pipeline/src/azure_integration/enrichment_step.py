"""Azure Text Analytics enrichment step for the processing pipeline."""

from __future__ import annotations

import logging
from typing import Any

from src.ingestion.base import Document

logger = logging.getLogger(__name__)


class AzureNLPEnrichmentStep:
    """Processing pipeline step that enriches documents with Azure Text Analytics.

    Adds sentiment, entities, key phrases, and language detection to document metadata.
    Plugs into the existing ProcessingPipeline as a callable step.
    """

    def __init__(self, endpoint: str, api_key: str, batch_size: int = 10) -> None:
        from src.azure_integration.text_analytics import AzureTextAnalytics

        self._client = AzureTextAnalytics(endpoint=endpoint, api_key=api_key)
        self._batch_size = batch_size

    def __call__(self, documents: list[Document]) -> list[Document]:
        """Enrich documents with NLP metadata."""
        enriched = []
        for i in range(0, len(documents), self._batch_size):
            batch = documents[i : i + self._batch_size]
            texts = [doc.text for doc in batch]

            try:
                sentiments = self._client.analyze_sentiment(texts)
                entities = self._client.extract_entities(texts)
                key_phrases = self._client.extract_key_phrases(texts)
            except Exception as e:
                logger.warning("Azure NLP enrichment failed for batch %d: %s", i, e)
                enriched.extend(batch)
                continue

            for j, doc in enumerate(batch):
                if j < len(sentiments) and "error" not in sentiments[j]:
                    doc.metadata["sentiment"] = sentiments[j]["sentiment"]
                    doc.metadata["sentiment_scores"] = sentiments[j]["confidence"]

                if j < len(entities) and "error" not in entities[j]:
                    doc.metadata["entities"] = entities[j]["entities"]
                    doc.metadata["entity_count"] = len(entities[j]["entities"])

                if j < len(key_phrases) and "error" not in key_phrases[j]:
                    doc.metadata["key_phrases"] = key_phrases[j]["key_phrases"]

                enriched.append(doc)

        logger.info("Enriched %d documents with Azure NLP", len(enriched))
        return enriched


class AzurePIIRedactionStep:
    """Processing pipeline step that uses Azure PII detection for redaction.

    More accurate than regex-based PII detection — uses Azure AI Language models.
    """

    def __init__(self, endpoint: str, api_key: str, batch_size: int = 10) -> None:
        from src.azure_integration.text_analytics import AzureTextAnalytics

        self._client = AzureTextAnalytics(endpoint=endpoint, api_key=api_key)
        self._batch_size = batch_size

    def __call__(self, documents: list[Document]) -> list[Document]:
        """Redact PII from documents using Azure AI."""
        redacted = []
        for i in range(0, len(documents), self._batch_size):
            batch = documents[i : i + self._batch_size]
            texts = [doc.text for doc in batch]

            try:
                pii_results = self._client.extract_pii(texts)
            except Exception as e:
                logger.warning("Azure PII redaction failed for batch %d: %s", i, e)
                redacted.extend(batch)
                continue

            for j, doc in enumerate(batch):
                if j < len(pii_results) and "error" not in pii_results[j]:
                    doc.text = pii_results[j]["redacted_text"]
                    doc.metadata["pii_entities_found"] = len(pii_results[j]["entities"])
                    doc.metadata["pii_categories"] = list(
                        set(e["category"] for e in pii_results[j]["entities"])
                    )
                redacted.append(doc)

        logger.info("PII-redacted %d documents via Azure", len(redacted))
        return redacted
