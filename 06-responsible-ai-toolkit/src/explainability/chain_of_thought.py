"""Extract and validate chain-of-thought reasoning steps from LLM outputs."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable

from src.config.logging_config import get_logger

logger = get_logger(__name__)


class StepType(str, Enum):
    PREMISE = "premise"
    INFERENCE = "inference"
    CONCLUSION = "conclusion"
    EVIDENCE = "evidence"
    ASSUMPTION = "assumption"
    UNKNOWN = "unknown"


@dataclass
class ReasoningStep:
    """A single step in a chain of thought."""

    index: int
    text: str
    step_type: StepType
    confidence: float = 1.0
    is_valid: bool = True
    validation_notes: str = ""
    dependencies: list[int] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "text": self.text,
            "step_type": self.step_type.value,
            "confidence": round(self.confidence, 4),
            "is_valid": self.is_valid,
            "validation_notes": self.validation_notes,
            "dependencies": self.dependencies,
        }


@dataclass
class ChainOfThought:
    """A complete chain-of-thought reasoning trace."""

    raw_text: str
    steps: list[ReasoningStep] = field(default_factory=list)
    is_valid: bool = True
    overall_confidence: float = 1.0
    validation_summary: str = ""

    @property
    def num_steps(self) -> int:
        return len(self.steps)

    @property
    def valid_steps(self) -> list[ReasoningStep]:
        return [s for s in self.steps if s.is_valid]

    @property
    def invalid_steps(self) -> list[ReasoningStep]:
        return [s for s in self.steps if not s.is_valid]

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_steps": self.num_steps,
            "is_valid": self.is_valid,
            "overall_confidence": round(self.overall_confidence, 4),
            "valid_step_count": len(self.valid_steps),
            "invalid_step_count": len(self.invalid_steps),
            "validation_summary": self.validation_summary,
            "steps": [s.to_dict() for s in self.steps],
        }


# Patterns for identifying step types
STEP_PATTERNS: dict[StepType, list[re.Pattern]] = {
    StepType.PREMISE: [
        re.compile(r"(?:given|we know|it is known|assuming|the fact|stated)\b", re.I),
    ],
    StepType.INFERENCE: [
        re.compile(r"(?:therefore|thus|hence|so|this means|it follows|consequently|implies)\b", re.I),
    ],
    StepType.CONCLUSION: [
        re.compile(r"(?:in conclusion|finally|overall|to summarize|the answer is|we conclude)\b", re.I),
    ],
    StepType.EVIDENCE: [
        re.compile(r"(?:because|since|due to|evidence|shows|indicates|according to|based on)\b", re.I),
    ],
    StepType.ASSUMPTION: [
        re.compile(r"(?:assume|suppose|let's say|if we|hypothetically)\b", re.I),
    ],
}


class ChainOfThoughtExtractor:
    """Extract structured reasoning steps from LLM outputs."""

    # Common delimiters for reasoning steps
    STEP_DELIMITERS = [
        re.compile(r"(?:^|\n)\s*(?:Step\s+)?\d+[\.\):\-]\s*", re.MULTILINE),
        re.compile(r"(?:^|\n)\s*[-*]\s+", re.MULTILINE),
        re.compile(r"(?:^|\n)\s*(?:First|Second|Third|Fourth|Fifth|Then|Next|Finally)[,:\s]", re.I | re.MULTILINE),
    ]

    def extract(self, text: str) -> ChainOfThought:
        """Extract reasoning steps from text.

        Identifies step boundaries, classifies step types, and builds
        a structured chain of thought.

        Args:
            text: LLM output containing reasoning.

        Returns:
            ChainOfThought with extracted steps.
        """
        raw_steps = self._split_steps(text)
        if not raw_steps:
            # If no clear steps found, treat each sentence as a step
            raw_steps = [s.strip() for s in re.split(r'[.!?]+', text) if s.strip()]

        steps: list[ReasoningStep] = []
        for i, step_text in enumerate(raw_steps):
            step_type = self._classify_step(step_text)
            dependencies = self._find_dependencies(step_text, i, raw_steps)

            steps.append(
                ReasoningStep(
                    index=i,
                    text=step_text.strip(),
                    step_type=step_type,
                    dependencies=dependencies,
                )
            )

        cot = ChainOfThought(raw_text=text, steps=steps)
        return cot

    def _split_steps(self, text: str) -> list[str]:
        """Split text into individual reasoning steps."""
        for pattern in self.STEP_DELIMITERS:
            parts = pattern.split(text)
            parts = [p.strip() for p in parts if p.strip()]
            if len(parts) >= 2:
                return parts
        return []

    def _classify_step(self, text: str) -> StepType:
        """Classify a step by its type using pattern matching."""
        for step_type, patterns in STEP_PATTERNS.items():
            for pattern in patterns:
                if pattern.search(text):
                    return step_type
        return StepType.UNKNOWN

    def _find_dependencies(
        self, text: str, current_idx: int, all_steps: list[str]
    ) -> list[int]:
        """Find which previous steps this step depends on."""
        deps: list[int] = []

        # Reference patterns
        ref_patterns = [
            re.compile(r"(?:from|by|using|per) (?:step\s+)?(\d+)", re.I),
            re.compile(r"(?:above|previous|earlier)", re.I),
        ]

        for pattern in ref_patterns:
            match = pattern.search(text)
            if match:
                groups = match.groups()
                if groups and groups[0]:
                    ref_idx = int(groups[0]) - 1  # Convert to 0-based
                    if 0 <= ref_idx < current_idx:
                        deps.append(ref_idx)
                elif current_idx > 0:
                    deps.append(current_idx - 1)

        # Inference/conclusion steps depend on previous step by default
        if not deps and current_idx > 0:
            step_type = self._classify_step(text)
            if step_type in (StepType.INFERENCE, StepType.CONCLUSION):
                deps.append(current_idx - 1)

        return deps


class ChainOfThoughtValidator:
    """Validate extracted reasoning chains for logical consistency."""

    def __init__(
        self,
        fact_check_fn: Callable[[str], tuple[bool, str]] | None = None,
        consistency_check_fn: Callable[[str, str], bool] | None = None,
    ) -> None:
        """
        Args:
            fact_check_fn: Optional function that checks if a claim is factual.
                          Returns (is_factual, explanation).
            consistency_check_fn: Optional function that checks if two statements
                                 are consistent. Returns True if consistent.
        """
        self.fact_check_fn = fact_check_fn
        self.consistency_check_fn = consistency_check_fn

    def validate(self, cot: ChainOfThought) -> ChainOfThought:
        """Validate a chain of thought.

        Checks:
        1. Structural validity (has premises and conclusion)
        2. Logical flow (steps reference previous steps correctly)
        3. Factual accuracy (if fact_check_fn is provided)
        4. Internal consistency (if consistency_check_fn is provided)

        Args:
            cot: Chain of thought to validate.

        Returns:
            Updated ChainOfThought with validation results.
        """
        issues: list[str] = []

        # 1. Structural check
        step_types = [s.step_type for s in cot.steps]
        has_premise = StepType.PREMISE in step_types or StepType.EVIDENCE in step_types
        has_conclusion = StepType.CONCLUSION in step_types or StepType.INFERENCE in step_types

        if not has_premise:
            issues.append("No clear premises or evidence found.")
        if not has_conclusion:
            issues.append("No clear conclusion or inference found.")

        # 2. Logical flow check
        for step in cot.steps:
            for dep in step.dependencies:
                if dep >= step.index:
                    step.is_valid = False
                    step.validation_notes = f"Forward reference to step {dep + 1}."
                    issues.append(f"Step {step.index + 1} has invalid forward reference.")

        # 3. Factual check
        if self.fact_check_fn:
            for step in cot.steps:
                if step.step_type in (StepType.PREMISE, StepType.EVIDENCE):
                    try:
                        is_factual, explanation = self.fact_check_fn(step.text)
                        if not is_factual:
                            step.is_valid = False
                            step.confidence *= 0.5
                            step.validation_notes = f"Factual issue: {explanation}"
                            issues.append(f"Step {step.index + 1}: {explanation}")
                    except Exception as exc:
                        logger.warning("fact_check_error", step=step.index, error=str(exc))

        # 4. Internal consistency
        if self.consistency_check_fn:
            for i in range(len(cot.steps)):
                for j in range(i + 1, len(cot.steps)):
                    try:
                        consistent = self.consistency_check_fn(
                            cot.steps[i].text, cot.steps[j].text
                        )
                        if not consistent:
                            issues.append(
                                f"Steps {i + 1} and {j + 1} may be inconsistent."
                            )
                            cot.steps[j].confidence *= 0.7
                    except Exception as exc:
                        logger.warning("consistency_check_error", error=str(exc))

        # Compute overall validity and confidence
        cot.is_valid = len(issues) == 0
        if cot.steps:
            cot.overall_confidence = sum(s.confidence for s in cot.steps) / len(cot.steps)
        cot.validation_summary = " | ".join(issues) if issues else "All checks passed."

        logger.info(
            "cot_validation_complete",
            num_steps=cot.num_steps,
            is_valid=cot.is_valid,
            confidence=cot.overall_confidence,
        )
        return cot
