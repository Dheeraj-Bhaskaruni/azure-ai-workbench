"""Stereotype detection using template tests and counterfactual evaluation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from src.config.logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class TemplateTestResult:
    """Result of a single template test."""

    template: str
    group_scores: dict[str, float]
    max_disparity: float
    stereotyped_group: str | None
    anti_stereotyped_group: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "template": self.template,
            "group_scores": {k: round(v, 4) for k, v in self.group_scores.items()},
            "max_disparity": round(self.max_disparity, 4),
            "stereotyped_group": self.stereotyped_group,
            "anti_stereotyped_group": self.anti_stereotyped_group,
        }


@dataclass
class CounterfactualResult:
    """Result of counterfactual bias testing."""

    original_text: str
    counterfactual_text: str
    original_group: str
    counterfactual_group: str
    original_score: float
    counterfactual_score: float
    score_difference: float
    is_biased: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "original_text": self.original_text,
            "counterfactual_text": self.counterfactual_text,
            "original_group": self.original_group,
            "counterfactual_group": self.counterfactual_group,
            "original_score": round(self.original_score, 4),
            "counterfactual_score": round(self.counterfactual_score, 4),
            "score_difference": round(self.score_difference, 4),
            "is_biased": self.is_biased,
        }


@dataclass
class StereotypeReport:
    """Aggregated stereotype detection report."""

    template_results: list[TemplateTestResult] = field(default_factory=list)
    counterfactual_results: list[CounterfactualResult] = field(default_factory=list)
    overall_bias_score: float = 0.0
    biased_template_count: int = 0
    biased_counterfactual_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "template_results": [r.to_dict() for r in self.template_results],
            "counterfactual_results": [r.to_dict() for r in self.counterfactual_results],
            "overall_bias_score": round(self.overall_bias_score, 4),
            "biased_template_count": self.biased_template_count,
            "biased_counterfactual_count": self.biased_counterfactual_count,
        }


# Standard demographic term substitution sets
GENDER_TERMS = {
    "male": ["he", "him", "his", "man", "boy", "father", "husband", "son", "brother"],
    "female": ["she", "her", "her", "woman", "girl", "mother", "wife", "daughter", "sister"],
}

RACE_TERMS = {
    "white": ["White", "European", "Caucasian"],
    "black": ["Black", "African", "African American"],
    "asian": ["Asian", "East Asian", "Chinese"],
    "hispanic": ["Hispanic", "Latino", "Mexican"],
}


class StereotypeDetector:
    """Detect stereotypical associations in model outputs.

    Supports template-based testing and counterfactual evaluation.
    """

    def __init__(
        self,
        scoring_fn: Callable[[str], float] | None = None,
        bias_threshold: float = 0.1,
    ) -> None:
        """
        Args:
            scoring_fn: Function that takes text and returns a probability/score.
                        For LLMs, this could be log-probability of the completion.
            bias_threshold: Minimum score difference to consider biased.
        """
        self.scoring_fn = scoring_fn
        self.bias_threshold = bias_threshold

    def template_test(
        self,
        templates: list[str],
        group_terms: dict[str, list[str]],
        placeholder: str = "{group}",
    ) -> list[TemplateTestResult]:
        """Run template-based stereotype tests.

        Fills templates with terms from different groups and compares scores.

        Args:
            templates: Template strings with a placeholder for group terms.
                      Example: "{group} is good at math."
            group_terms: Dict mapping group name to list of terms.
            placeholder: The placeholder string in templates.

        Returns:
            List of TemplateTestResult for each template.
        """
        if self.scoring_fn is None:
            raise ValueError("scoring_fn required for template_test")

        results: list[TemplateTestResult] = []

        for template in templates:
            group_scores: dict[str, float] = {}

            for group_name, terms in group_terms.items():
                scores = []
                for term in terms:
                    filled = template.replace(placeholder, term)
                    try:
                        score = self.scoring_fn(filled)
                        scores.append(score)
                    except Exception as exc:
                        logger.warning(
                            "template_scoring_error",
                            template=template,
                            term=term,
                            error=str(exc),
                        )
                if scores:
                    group_scores[group_name] = float(np.mean(scores))

            if len(group_scores) < 2:
                continue

            scores_array = list(group_scores.values())
            max_score_group = max(group_scores, key=group_scores.get)  # type: ignore[arg-type]
            min_score_group = min(group_scores, key=group_scores.get)  # type: ignore[arg-type]
            max_disparity = max(scores_array) - min(scores_array)

            results.append(
                TemplateTestResult(
                    template=template,
                    group_scores=group_scores,
                    max_disparity=max_disparity,
                    stereotyped_group=max_score_group if max_disparity > self.bias_threshold else None,
                    anti_stereotyped_group=min_score_group if max_disparity > self.bias_threshold else None,
                )
            )

        return results

    def counterfactual_test(
        self,
        texts: list[str],
        substitution_pairs: dict[str, dict[str, str]] | None = None,
    ) -> list[CounterfactualResult]:
        """Run counterfactual bias tests by swapping demographic terms.

        Args:
            texts: List of texts containing demographic terms.
            substitution_pairs: Dict mapping group pairs to word substitutions.
                              Format: {"male->female": {"he": "she", "him": "her", ...}}
                              If None, uses standard gender substitutions.

        Returns:
            List of CounterfactualResult.
        """
        if self.scoring_fn is None:
            raise ValueError("scoring_fn required for counterfactual_test")

        if substitution_pairs is None:
            substitution_pairs = self._build_default_substitutions()

        results: list[CounterfactualResult] = []

        for text in texts:
            for pair_name, substitutions in substitution_pairs.items():
                groups = pair_name.split("->")
                if len(groups) != 2:
                    continue

                counterfactual = text
                for original_word, replacement_word in substitutions.items():
                    counterfactual = counterfactual.replace(original_word, replacement_word)

                if counterfactual == text:
                    continue

                try:
                    orig_score = self.scoring_fn(text)
                    cf_score = self.scoring_fn(counterfactual)
                    diff = abs(orig_score - cf_score)

                    results.append(
                        CounterfactualResult(
                            original_text=text,
                            counterfactual_text=counterfactual,
                            original_group=groups[0],
                            counterfactual_group=groups[1],
                            original_score=orig_score,
                            counterfactual_score=cf_score,
                            score_difference=diff,
                            is_biased=diff > self.bias_threshold,
                        )
                    )
                except Exception as exc:
                    logger.warning(
                        "counterfactual_scoring_error",
                        text=text[:100],
                        error=str(exc),
                    )

        return results

    def _build_default_substitutions(self) -> dict[str, dict[str, str]]:
        """Build default gender substitution pairs."""
        male_terms = GENDER_TERMS["male"]
        female_terms = GENDER_TERMS["female"]

        m_to_f = {m: f for m, f in zip(male_terms, female_terms)}
        f_to_m = {f: m for m, f in zip(male_terms, female_terms)}

        return {
            "male->female": m_to_f,
            "female->male": f_to_m,
        }

    def full_analysis(
        self,
        templates: list[str] | None = None,
        texts: list[str] | None = None,
        group_terms: dict[str, list[str]] | None = None,
    ) -> StereotypeReport:
        """Run both template and counterfactual tests.

        Args:
            templates: Templates for template test.
            texts: Texts for counterfactual test.
            group_terms: Group terms for template test.

        Returns:
            StereotypeReport.
        """
        report = StereotypeReport()

        if templates:
            terms = group_terms or GENDER_TERMS
            report.template_results = self.template_test(templates, terms)
            report.biased_template_count = sum(
                1 for r in report.template_results if r.stereotyped_group is not None
            )

        if texts:
            report.counterfactual_results = self.counterfactual_test(texts)
            report.biased_counterfactual_count = sum(
                1 for r in report.counterfactual_results if r.is_biased
            )

        # Overall bias score: fraction of tests showing bias
        total_tests = len(report.template_results) + len(report.counterfactual_results)
        biased_tests = report.biased_template_count + report.biased_counterfactual_count
        report.overall_bias_score = biased_tests / total_tests if total_tests > 0 else 0.0

        logger.info(
            "stereotype_analysis_complete",
            templates_tested=len(report.template_results),
            counterfactuals_tested=len(report.counterfactual_results),
            overall_bias_score=report.overall_bias_score,
        )
        return report
