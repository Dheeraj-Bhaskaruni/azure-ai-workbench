"""Azure AI Content Safety — toxicity, hate, violence, self-harm detection."""

from __future__ import annotations

import logging
import os
from typing import Any, Optional

logger = logging.getLogger(__name__)


class AzureContentSafety:
    """Azure AI Content Safety for text moderation.

    Uses the Azure Content Safety API to detect harmful content
    across categories: hate, violence, self-harm, sexual.
    """

    CATEGORIES = ["Hate", "Violence", "SelfHarm", "Sexual"]

    def __init__(
        self,
        endpoint: Optional[str] = None,
        api_key: Optional[str] = None,
    ) -> None:
        self._endpoint = endpoint or os.getenv("AZURE_CONTENT_SAFETY_ENDPOINT")
        self._api_key = api_key or os.getenv("AZURE_CONTENT_SAFETY_KEY")
        self._client = None

    def _get_client(self):
        if self._client is None:
            from azure.ai.contentsafety import ContentSafetyClient
            from azure.core.credentials import AzureKeyCredential

            if not self._endpoint or not self._api_key:
                raise ValueError(
                    "Azure Content Safety not configured. "
                    "Set AZURE_CONTENT_SAFETY_ENDPOINT and AZURE_CONTENT_SAFETY_KEY"
                )
            self._client = ContentSafetyClient(
                endpoint=self._endpoint,
                credential=AzureKeyCredential(self._api_key),
            )
            logger.info("Azure Content Safety client initialized: %s", self._endpoint)
        return self._client

    def analyze_text(self, text: str) -> dict[str, Any]:
        """Analyze text for harmful content.

        Returns severity scores (0-6) for each category.
        """
        from azure.ai.contentsafety.models import AnalyzeTextOptions

        client = self._get_client()
        request = AnalyzeTextOptions(text=text)
        response = client.analyze_text(request)

        results = {
            "text_preview": text[:100] + "..." if len(text) > 100 else text,
            "categories": {},
            "is_safe": True,
            "max_severity": 0,
        }

        for category in response.categories_analysis:
            severity = category.severity
            results["categories"][category.category] = {
                "severity": severity,
                "safe": severity <= 2,
            }
            if severity > results["max_severity"]:
                results["max_severity"] = severity
            if severity > 2:
                results["is_safe"] = False

        return results

    def analyze_batch(self, texts: list[str]) -> list[dict[str, Any]]:
        """Analyze a batch of texts for harmful content."""
        results = []
        for text in texts:
            try:
                results.append(self.analyze_text(text))
            except Exception as e:
                results.append({"error": str(e), "text_preview": text[:50]})

        safe_count = sum(1 for r in results if r.get("is_safe", False))
        logger.info(
            "Batch analysis complete: %d/%d safe", safe_count, len(results)
        )
        return results

    def get_blocklist(self, name: str) -> dict[str, Any]:
        """Get a text blocklist."""
        client = self._get_client()
        blocklist = client.get_text_blocklist(blocklist_name=name)
        return {
            "name": blocklist.blocklist_name,
            "description": blocklist.description,
        }

    def add_to_blocklist(self, name: str, items: list[str], description: str = "") -> dict[str, Any]:
        """Add items to a text blocklist."""
        from azure.ai.contentsafety.models import (
            AddOrUpdateTextBlocklistItemsOptions,
            TextBlocklistItem,
        )

        client = self._get_client()
        block_items = [TextBlocklistItem(text=item, description=description) for item in items]
        options = AddOrUpdateTextBlocklistItemsOptions(blocklist_items=block_items)
        result = client.add_or_update_blocklist_items(blocklist_name=name, options=options)

        return {
            "blocklist": name,
            "items_added": len(result.blocklist_items),
        }
