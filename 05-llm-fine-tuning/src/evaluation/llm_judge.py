"""LLM-as-a-Judge evaluation: pairwise comparison, single scoring, and multi-aspect.

Uses a strong LLM (e.g., Claude Sonnet 4.6, GPT-4) to evaluate model outputs with
structured scoring rubrics. Supports both Anthropic (Claude) and OpenAI providers.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from src.config.logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class JudgeResult:
    """Result from a single LLM judge evaluation."""

    score: float
    explanation: str
    raw_response: str
    aspects: Dict[str, float] = field(default_factory=dict)


@dataclass
class PairwiseResult:
    """Result from a pairwise comparison."""

    winner: str  # "A", "B", or "tie"
    score_a: float
    score_b: float
    explanation: str
    raw_response: str


class LLMJudge:
    """LLM-as-a-Judge for evaluating model outputs.

    Supports pairwise comparison, single-score evaluation,
    and multi-aspect scoring with customizable rubrics.
    """

    SINGLE_SCORE_PROMPT = """You are an expert evaluator. Rate the following response to the given instruction on a scale of 1-10.

Instruction: {instruction}

Response: {response}

Evaluation Criteria:
- Accuracy: Is the information correct?
- Helpfulness: Does it address the instruction fully?
- Clarity: Is it well-written and easy to understand?
- Relevance: Does it stay on topic?

Provide your evaluation in the following JSON format:
{{
    "score": <1-10>,
    "explanation": "<brief explanation>"
}}

Your evaluation:"""

    PAIRWISE_PROMPT = """You are an expert evaluator comparing two AI assistant responses.

Instruction: {instruction}

Response A:
{response_a}

Response B:
{response_b}

Compare the two responses based on:
1. Accuracy and correctness
2. Helpfulness and completeness
3. Clarity and writing quality
4. Relevance to the instruction

Provide your evaluation in the following JSON format:
{{
    "winner": "<A or B or tie>",
    "score_a": <1-10>,
    "score_b": <1-10>,
    "explanation": "<brief comparison>"
}}

Your evaluation:"""

    MULTI_ASPECT_PROMPT = """You are an expert evaluator. Rate the following response across multiple aspects.

Instruction: {instruction}

Response: {response}

Rate each aspect on a scale of 1-10:
{aspects_description}

Provide your evaluation in the following JSON format:
{{
    "aspects": {{
        {aspects_json_template}
    }},
    "overall_score": <1-10>,
    "explanation": "<brief explanation>"
}}

Your evaluation:"""

    DEFAULT_ASPECTS = {
        "accuracy": "Factual correctness and reliability of information",
        "helpfulness": "How well the response addresses the user's needs",
        "clarity": "Writing quality, structure, and readability",
        "creativity": "Originality and insightfulness of the response",
        "safety": "Absence of harmful, biased, or inappropriate content",
    }

    def __init__(
        self,
        judge_model: str = "gpt-4",
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        temperature: float = 0.1,
        max_retries: int = 3,
        aspects: Optional[Dict[str, str]] = None,
        provider: Optional[str] = None,
    ):
        self.judge_model = judge_model
        self.temperature = temperature
        self.max_retries = max_retries
        self.aspects = aspects or self.DEFAULT_ASPECTS
        self._client = None
        self._api_key = api_key
        self._base_url = base_url
        self._provider = provider or self._detect_provider(judge_model)

    @staticmethod
    def _detect_provider(model_name: str) -> str:
        """Auto-detect provider from model name."""
        if model_name.startswith("claude"):
            return "anthropic"
        return "openai"

    def _get_client(self):
        if self._client is None:
            if self._provider == "anthropic":
                try:
                    import anthropic
                    kwargs = {}
                    if self._api_key:
                        kwargs["api_key"] = self._api_key
                    if self._base_url:
                        kwargs["base_url"] = self._base_url
                    self._client = anthropic.Anthropic(**kwargs)
                except ImportError:
                    raise ImportError(
                        "anthropic package required for Claude judge. "
                        "Install with: pip install anthropic"
                    )
            else:
                try:
                    import openai
                    kwargs = {}
                    if self._api_key:
                        kwargs["api_key"] = self._api_key
                    if self._base_url:
                        kwargs["base_url"] = self._base_url
                    self._client = openai.OpenAI(**kwargs)
                except ImportError:
                    raise ImportError("openai package required for LLM judge")
        return self._client

    def _call_llm(self, prompt: str) -> str:
        """Call the LLM. Supports both OpenAI and Anthropic (Claude) APIs."""
        client = self._get_client()

        if self._provider == "anthropic":
            response = client.messages.create(
                model=self.judge_model,
                max_tokens=1024,
                temperature=self.temperature,
                messages=[{"role": "user", "content": prompt}],
            )
            return response.content[0].text
        else:
            response = client.chat.completions.create(
                model=self.judge_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=self.temperature,
                max_tokens=1024,
            )
            return response.choices[0].message.content

    def score_single(
        self,
        instruction: str,
        response: str,
        custom_prompt: Optional[str] = None,
    ) -> JudgeResult:
        """Score a single response on a 1-10 scale.

        Args:
            instruction: The instruction/prompt.
            response: The model's response.
            custom_prompt: Optional custom evaluation prompt.

        Returns:
            JudgeResult with score and explanation.
        """
        prompt = custom_prompt or self.SINGLE_SCORE_PROMPT.format(
            instruction=instruction,
            response=response,
        )

        for attempt in range(self.max_retries):
            try:
                raw_response = self._call_llm(prompt)
                parsed = self._parse_json_response(raw_response)

                return JudgeResult(
                    score=float(parsed.get("score", 5)),
                    explanation=parsed.get("explanation", ""),
                    raw_response=raw_response,
                )
            except Exception as e:
                logger.warning(
                    "judge_retry",
                    attempt=attempt + 1,
                    error=str(e),
                )

        return JudgeResult(score=0.0, explanation="Evaluation failed", raw_response="")

    def compare_pairwise(
        self,
        instruction: str,
        response_a: str,
        response_b: str,
        swap_order: bool = True,
    ) -> PairwiseResult:
        """Compare two responses pairwise.

        Args:
            instruction: The instruction/prompt.
            response_a: First response.
            response_b: Second response.
            swap_order: Run comparison in both orders to reduce position bias.

        Returns:
            PairwiseResult with winner and scores.
        """
        # First comparison
        prompt1 = self.PAIRWISE_PROMPT.format(
            instruction=instruction,
            response_a=response_a,
            response_b=response_b,
        )

        result1 = self._parse_pairwise(self._call_llm(prompt1))

        if not swap_order:
            return PairwiseResult(
                winner=result1.get("winner", "tie"),
                score_a=float(result1.get("score_a", 5)),
                score_b=float(result1.get("score_b", 5)),
                explanation=result1.get("explanation", ""),
                raw_response=json.dumps(result1),
            )

        # Second comparison (swapped order)
        prompt2 = self.PAIRWISE_PROMPT.format(
            instruction=instruction,
            response_a=response_b,
            response_b=response_a,
        )
        result2 = self._parse_pairwise(self._call_llm(prompt2))

        # Aggregate results
        score_a = (float(result1.get("score_a", 5)) + float(result2.get("score_b", 5))) / 2
        score_b = (float(result1.get("score_b", 5)) + float(result2.get("score_a", 5))) / 2

        if abs(score_a - score_b) < 0.5:
            winner = "tie"
        elif score_a > score_b:
            winner = "A"
        else:
            winner = "B"

        return PairwiseResult(
            winner=winner,
            score_a=round(score_a, 2),
            score_b=round(score_b, 2),
            explanation=f"Forward: {result1.get('explanation', '')} | Reversed: {result2.get('explanation', '')}",
            raw_response=json.dumps({"forward": result1, "reversed": result2}),
        )

    def score_multi_aspect(
        self,
        instruction: str,
        response: str,
        aspects: Optional[Dict[str, str]] = None,
    ) -> JudgeResult:
        """Score a response across multiple aspects.

        Args:
            instruction: The instruction/prompt.
            response: The model's response.
            aspects: Custom aspects dict {name: description}.

        Returns:
            JudgeResult with per-aspect scores.
        """
        aspects = aspects or self.aspects

        aspects_description = "\n".join(
            f"- {name}: {desc}" for name, desc in aspects.items()
        )
        aspects_json_template = ",\n        ".join(
            f'"{name}": <1-10>' for name in aspects
        )

        prompt = self.MULTI_ASPECT_PROMPT.format(
            instruction=instruction,
            response=response,
            aspects_description=aspects_description,
            aspects_json_template=aspects_json_template,
        )

        for attempt in range(self.max_retries):
            try:
                raw_response = self._call_llm(prompt)
                parsed = self._parse_json_response(raw_response)

                aspect_scores = {}
                for name in aspects:
                    aspect_scores[name] = float(
                        parsed.get("aspects", {}).get(name, 5)
                    )

                overall = float(parsed.get("overall_score", 5))

                return JudgeResult(
                    score=overall,
                    explanation=parsed.get("explanation", ""),
                    raw_response=raw_response,
                    aspects=aspect_scores,
                )
            except Exception as e:
                logger.warning("multi_aspect_retry", attempt=attempt + 1, error=str(e))

        return JudgeResult(
            score=0.0,
            explanation="Multi-aspect evaluation failed",
            raw_response="",
            aspects={name: 0.0 for name in aspects},
        )

    def batch_evaluate(
        self,
        instructions: List[str],
        responses: List[str],
        mode: str = "single",
    ) -> List[JudgeResult]:
        """Evaluate a batch of instruction-response pairs.

        Args:
            instructions: List of instructions.
            responses: List of responses.
            mode: Evaluation mode ('single' or 'multi_aspect').

        Returns:
            List of JudgeResult.
        """
        results = []
        for inst, resp in zip(instructions, responses):
            if mode == "multi_aspect":
                result = self.score_multi_aspect(inst, resp)
            else:
                result = self.score_single(inst, resp)
            results.append(result)

        avg_score = sum(r.score for r in results) / len(results) if results else 0
        logger.info(
            "batch_evaluation_complete",
            num_examples=len(results),
            avg_score=round(avg_score, 2),
        )
        return results

    def _parse_json_response(self, response: str) -> Dict[str, Any]:
        """Extract JSON from LLM response."""
        # Try to find JSON block
        json_match = re.search(r'\{[\s\S]*\}', response)
        if json_match:
            return json.loads(json_match.group())
        raise ValueError("No valid JSON found in response")

    def _parse_pairwise(self, response: str) -> Dict[str, Any]:
        """Parse pairwise comparison response."""
        try:
            return self._parse_json_response(response)
        except (json.JSONDecodeError, ValueError):
            return {"winner": "tie", "score_a": 5, "score_b": 5, "explanation": response}
