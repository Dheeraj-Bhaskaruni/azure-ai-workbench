"""Azure OpenAI client for LLM-as-Judge and synthetic data generation."""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, Optional

from openai import AzureOpenAI

logger = logging.getLogger(__name__)


class AzureLLMClient:
    """Drop-in replacement for LLMClient that uses Azure OpenAI.

    Uses the rag-openai-svc Azure OpenAI resource for GPT-4o access.
    """

    def __init__(
        self,
        model_name: str = "gpt-4o",
        endpoint: Optional[str] = None,
        api_key: Optional[str] = None,
        api_version: Optional[str] = None,
        deployment_name: Optional[str] = None,
    ) -> None:
        self.model_name = model_name
        self._endpoint = endpoint or os.getenv("AZURE_OPENAI_ENDPOINT")
        self._api_key = api_key or os.getenv("AZURE_OPENAI_API_KEY")
        self._api_version = api_version or os.getenv("AZURE_OPENAI_API_VERSION", "2024-12-01-preview")
        self._deployment = deployment_name or os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT", "gpt-4o")
        self._client: Optional[AzureOpenAI] = None

    def _get_client(self) -> AzureOpenAI:
        if self._client is None:
            if not self._endpoint or not self._api_key:
                raise ValueError(
                    "Azure OpenAI not configured. Set AZURE_OPENAI_ENDPOINT and AZURE_OPENAI_API_KEY"
                )
            self._client = AzureOpenAI(
                azure_endpoint=self._endpoint,
                api_key=self._api_key,
                api_version=self._api_version,
            )
            logger.info("Azure OpenAI client initialized: %s", self._endpoint)
        return self._client

    def generate(
        self,
        prompt: str,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        top_p: float = 0.95,
    ) -> str:
        """Generate text using Azure OpenAI."""
        client = self._get_client()
        response = client.chat.completions.create(
            model=self._deployment,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=max_tokens,
            top_p=top_p,
        )
        return response.choices[0].message.content


class AzureLLMJudge:
    """LLM-as-Judge using Azure OpenAI (GPT-4o via rag-openai-svc).

    Drop-in replacement for LLMJudge from src.evaluation.llm_judge.
    """

    def __init__(
        self,
        deployment_name: Optional[str] = None,
        endpoint: Optional[str] = None,
        api_key: Optional[str] = None,
        api_version: Optional[str] = None,
        temperature: float = 0.1,
        max_retries: int = 3,
    ) -> None:
        self._deployment = deployment_name or os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT", "gpt-4o")
        self._endpoint = endpoint or os.getenv("AZURE_OPENAI_ENDPOINT")
        self._api_key = api_key or os.getenv("AZURE_OPENAI_API_KEY")
        self._api_version = api_version or os.getenv("AZURE_OPENAI_API_VERSION", "2024-12-01-preview")
        self.temperature = temperature
        self.max_retries = max_retries
        self._client: Optional[AzureOpenAI] = None

    def _get_client(self) -> AzureOpenAI:
        if self._client is None:
            self._client = AzureOpenAI(
                azure_endpoint=self._endpoint,
                api_key=self._api_key,
                api_version=self._api_version,
            )
        return self._client

    def _call_llm(self, prompt: str) -> str:
        client = self._get_client()
        response = client.chat.completions.create(
            model=self._deployment,
            messages=[{"role": "user", "content": prompt}],
            temperature=self.temperature,
            max_tokens=1024,
        )
        return response.choices[0].message.content

    def score_single(self, instruction: str, response: str) -> Dict[str, Any]:
        """Score a single response on a 1-10 scale."""
        import json
        import re

        prompt = f"""You are an expert evaluator. Rate the following response on a scale of 1-10.

Instruction: {instruction}

Response: {response}

Provide your evaluation in JSON format:
{{"score": <1-10>, "explanation": "<brief explanation>"}}

Your evaluation:"""

        for attempt in range(self.max_retries):
            try:
                raw = self._call_llm(prompt)
                match = re.search(r'\{[\s\S]*\}', raw)
                if match:
                    parsed = json.loads(match.group())
                    return {
                        "score": float(parsed.get("score", 5)),
                        "explanation": parsed.get("explanation", ""),
                        "raw_response": raw,
                    }
            except Exception as e:
                logger.warning("Azure judge retry %d: %s", attempt + 1, e)

        return {"score": 0.0, "explanation": "Evaluation failed", "raw_response": ""}

    def compare_pairwise(
        self, instruction: str, response_a: str, response_b: str
    ) -> Dict[str, Any]:
        """Compare two responses pairwise."""
        import json
        import re

        prompt = f"""You are an expert evaluator comparing two AI responses.

Instruction: {instruction}

Response A: {response_a}

Response B: {response_b}

Compare and provide JSON:
{{"winner": "<A or B or tie>", "score_a": <1-10>, "score_b": <1-10>, "explanation": "<comparison>"}}

Your evaluation:"""

        try:
            raw = self._call_llm(prompt)
            match = re.search(r'\{[\s\S]*\}', raw)
            if match:
                parsed = json.loads(match.group())
                return {
                    "winner": parsed.get("winner", "tie"),
                    "score_a": float(parsed.get("score_a", 5)),
                    "score_b": float(parsed.get("score_b", 5)),
                    "explanation": parsed.get("explanation", ""),
                }
        except Exception as e:
            logger.warning("Azure pairwise failed: %s", e)

        return {"winner": "tie", "score_a": 5, "score_b": 5, "explanation": "Evaluation failed"}
