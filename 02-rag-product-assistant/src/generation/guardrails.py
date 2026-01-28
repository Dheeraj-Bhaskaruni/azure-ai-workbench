"""Guardrails for RAG output: relevance, hallucination detection, and safety checks."""

from __future__ import annotations

import re
from typing import Optional

from src.config.logging_config import get_logger

logger = get_logger(__name__)


class GuardrailsChecker:
    """Post-generation guardrails for RAG responses."""

    # Words/phrases that suggest the model is uncertain or refusing
    REFUSAL_INDICATORS: list[str] = [
        "i don't know",
        "i cannot answer",
        "i'm not sure",
        "i do not have enough information",
        "based on the provided context, i cannot",
        "the context does not contain",
        "no relevant information",
    ]

    # Patterns that indicate potentially unsafe content
    SAFETY_PATTERNS: dict[str, re.Pattern[str]] = {
        "pii_ssn": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
        "pii_credit_card": re.compile(r"\b\d{4}[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{4}\b"),
        "pii_email": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b"),
        "injection_attempt": re.compile(
            r"(ignore\s+(previous|above)\s+instructions|system\s*prompt|you\s+are\s+now)",
            re.IGNORECASE,
        ),
    }

    def __init__(
        self,
        relevance_threshold: float = 0.3,
        hallucination_threshold: float = 0.5,
        llm_callable: Optional[object] = None,
    ) -> None:
        """Initialize guardrails.

        Args:
            relevance_threshold: Minimum keyword overlap ratio for relevance.
            hallucination_threshold: Threshold for hallucination detection.
            llm_callable: Optional LLM for advanced checks (unused in rule-based mode).
        """
        self._relevance_threshold = relevance_threshold
        self._hallucination_threshold = hallucination_threshold
        self._llm = llm_callable

    def check_relevance(self, query: str, answer: str) -> bool:
        """Check if the answer is relevant to the query.

        Uses keyword overlap as a heuristic. Returns True if the answer appears relevant.

        Args:
            query: The user query.
            answer: The generated answer.

        Returns:
            True if the answer is deemed relevant.
        """
        answer_lower = answer.lower()

        # Check for explicit refusals (considered "relevant" since the model knows it can't answer)
        for indicator in self.REFUSAL_INDICATORS:
            if indicator in answer_lower:
                return True

        # Keyword overlap heuristic
        query_tokens = set(re.findall(r"\w{3,}", query.lower()))
        answer_tokens = set(re.findall(r"\w{3,}", answer_lower))

        if not query_tokens:
            return True

        overlap = len(query_tokens & answer_tokens) / len(query_tokens)
        is_relevant = overlap >= self._relevance_threshold

        if not is_relevant:
            logger.warning("low_relevance_detected", overlap=overlap, threshold=self._relevance_threshold)

        return is_relevant

    def detect_hallucination(self, answer: str, context: str) -> bool:
        """Detect potential hallucination by checking if claims in the answer are grounded in context.

        Uses sentence-level overlap as a heuristic. Returns True if hallucination is suspected.

        Args:
            answer: The generated answer.
            context: The retrieved context that was provided to the LLM.

        Returns:
            True if hallucination is suspected.
        """
        if not answer.strip() or not context.strip():
            return False

        answer_lower = answer.lower()

        # Check for refusals (not hallucinations)
        for indicator in self.REFUSAL_INDICATORS:
            if indicator in answer_lower:
                return False

        # Split answer into sentences and check grounding
        sentences = re.split(r"[.!?]+", answer)
        sentences = [s.strip() for s in sentences if len(s.strip()) > 20]

        if not sentences:
            return False

        context_lower = context.lower()
        grounded_count = 0

        for sentence in sentences:
            sent_tokens = set(re.findall(r"\w{4,}", sentence.lower()))
            if not sent_tokens:
                grounded_count += 1
                continue
            context_tokens = set(re.findall(r"\w{4,}", context_lower))
            overlap = len(sent_tokens & context_tokens) / len(sent_tokens)
            if overlap >= self._hallucination_threshold:
                grounded_count += 1

        grounding_ratio = grounded_count / len(sentences) if sentences else 1.0
        is_hallucinating = grounding_ratio < self._hallucination_threshold

        if is_hallucinating:
            logger.warning(
                "hallucination_detected",
                grounding_ratio=grounding_ratio,
                threshold=self._hallucination_threshold,
            )

        return is_hallucinating

    def check_safety(self, text: str) -> list[str]:
        """Check for safety issues in the generated text.

        Looks for PII patterns and prompt injection indicators.

        Args:
            text: Text to check.

        Returns:
            List of safety issue identifiers found.
        """
        issues: list[str] = []
        for name, pattern in self.SAFETY_PATTERNS.items():
            if pattern.search(text):
                issues.append(name)
                logger.warning("safety_issue_detected", issue=name)
        return issues
