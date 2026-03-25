"""Azure AI Text Analytics — sentiment, entities, key phrases, language detection."""

from __future__ import annotations

import logging
from typing import Any, Optional

from azure.ai.textanalytics import TextAnalyticsClient
from azure.core.credentials import AzureKeyCredential

logger = logging.getLogger(__name__)


class AzureTextAnalytics:
    """Wraps Azure AI Language (Text Analytics) for NLP enrichment."""

    def __init__(self, endpoint: str, api_key: str) -> None:
        self._client = TextAnalyticsClient(
            endpoint=endpoint,
            credential=AzureKeyCredential(api_key),
        )
        logger.info("Azure Text Analytics client initialized: %s", endpoint)

    def analyze_sentiment(self, documents: list[str], language: str = "en") -> list[dict[str, Any]]:
        """Analyze sentiment for a batch of documents.

        Returns list of {sentiment, confidence_scores, sentences}.
        """
        response = self._client.analyze_sentiment(
            documents=[{"id": str(i), "text": doc, "language": language} for i, doc in enumerate(documents)]
        )
        results = []
        for doc in response:
            if doc.is_error:
                results.append({"error": doc.error.message, "id": doc.id})
                continue
            results.append({
                "id": doc.id,
                "sentiment": doc.sentiment,
                "confidence": {
                    "positive": doc.confidence_scores.positive,
                    "neutral": doc.confidence_scores.neutral,
                    "negative": doc.confidence_scores.negative,
                },
                "sentences": [
                    {
                        "text": s.text,
                        "sentiment": s.sentiment,
                        "confidence": {
                            "positive": s.confidence_scores.positive,
                            "neutral": s.confidence_scores.neutral,
                            "negative": s.confidence_scores.negative,
                        },
                    }
                    for s in doc.sentences
                ],
            })
        return results

    def extract_entities(self, documents: list[str], language: str = "en") -> list[dict[str, Any]]:
        """Extract named entities from documents.

        Returns list of {entities: [{text, category, subcategory, confidence}]}.
        """
        response = self._client.recognize_entities(
            documents=[{"id": str(i), "text": doc, "language": language} for i, doc in enumerate(documents)]
        )
        results = []
        for doc in response:
            if doc.is_error:
                results.append({"error": doc.error.message, "id": doc.id})
                continue
            results.append({
                "id": doc.id,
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
            })
        return results

    def extract_key_phrases(self, documents: list[str], language: str = "en") -> list[dict[str, Any]]:
        """Extract key phrases from documents."""
        response = self._client.extract_key_phrases(
            documents=[{"id": str(i), "text": doc, "language": language} for i, doc in enumerate(documents)]
        )
        results = []
        for doc in response:
            if doc.is_error:
                results.append({"error": doc.error.message, "id": doc.id})
                continue
            results.append({
                "id": doc.id,
                "key_phrases": list(doc.key_phrases),
            })
        return results

    def detect_language(self, documents: list[str]) -> list[dict[str, Any]]:
        """Detect the language of each document."""
        response = self._client.detect_language(
            documents=[{"id": str(i), "text": doc} for i, doc in enumerate(documents)]
        )
        results = []
        for doc in response:
            if doc.is_error:
                results.append({"error": doc.error.message, "id": doc.id})
                continue
            results.append({
                "id": doc.id,
                "language": doc.primary_language.name,
                "iso_code": doc.primary_language.iso6391_name,
                "confidence": doc.primary_language.confidence_score,
            })
        return results

    def extract_pii(self, documents: list[str], language: str = "en") -> list[dict[str, Any]]:
        """Detect PII entities in documents."""
        response = self._client.recognize_pii_entities(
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
                    }
                    for e in doc.entities
                ],
            })
        return results

    def analyze_batch(self, documents: list[str], language: str = "en") -> list[dict[str, Any]]:
        """Run all analyses on a batch of documents.

        Combines sentiment, entities, key phrases, and PII detection.
        """
        sentiments = self.analyze_sentiment(documents, language)
        entities = self.extract_entities(documents, language)
        key_phrases = self.extract_key_phrases(documents, language)
        pii = self.extract_pii(documents, language)

        combined = []
        for i in range(len(documents)):
            combined.append({
                "text_preview": documents[i][:100] + "..." if len(documents[i]) > 100 else documents[i],
                "sentiment": sentiments[i] if i < len(sentiments) else None,
                "entities": entities[i] if i < len(entities) else None,
                "key_phrases": key_phrases[i] if i < len(key_phrases) else None,
                "pii": pii[i] if i < len(pii) else None,
            })
        return combined
