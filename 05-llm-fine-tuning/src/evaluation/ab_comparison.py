"""A/B comparison evaluation with statistical testing.

Compares two models side-by-side using automated metrics and
LLM judge with Wilcoxon signed-rank test for significance.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.config.logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class ABResult:
    """Result of an A/B comparison between two models."""

    model_a_name: str
    model_b_name: str
    num_examples: int
    model_a_wins: int
    model_b_wins: int
    ties: int
    model_a_avg_score: float
    model_b_avg_score: float
    p_value: float
    statistically_significant: bool
    effect_size: float
    winner: str  # "model_a", "model_b", or "tie"
    per_example: List[Dict[str, Any]] = field(default_factory=list)

    def summary(self) -> Dict[str, Any]:
        return {
            "model_a": self.model_a_name,
            "model_b": self.model_b_name,
            "num_examples": self.num_examples,
            "model_a_wins": self.model_a_wins,
            "model_b_wins": self.model_b_wins,
            "ties": self.ties,
            "model_a_avg_score": round(self.model_a_avg_score, 4),
            "model_b_avg_score": round(self.model_b_avg_score, 4),
            "p_value": round(self.p_value, 6),
            "significant": self.statistically_significant,
            "effect_size": round(self.effect_size, 4),
            "winner": self.winner,
        }


class ABComparison:
    """A/B comparison evaluator for two models.

    Supports metric-based and LLM-judge-based comparison with
    Wilcoxon signed-rank test for statistical significance.
    """

    def __init__(
        self,
        model_a=None,
        model_b=None,
        tokenizer_a=None,
        tokenizer_b=None,
        model_a_name: str = "Model A",
        model_b_name: str = "Model B",
        judge=None,
        significance_level: float = 0.05,
    ):
        self.model_a = model_a
        self.model_b = model_b
        self.tokenizer_a = tokenizer_a
        self.tokenizer_b = tokenizer_b
        self.model_a_name = model_a_name
        self.model_b_name = model_b_name
        self.judge = judge
        self.significance_level = significance_level

    def compare_with_judge(
        self,
        instructions: List[str],
        references: Optional[List[str]] = None,
        max_new_tokens: int = 256,
    ) -> ABResult:
        """Compare two models using an LLM judge.

        Args:
            instructions: List of instructions/prompts.
            references: Optional reference outputs.
            max_new_tokens: Max tokens to generate.

        Returns:
            ABResult with comparison statistics.
        """
        import torch

        scores_a, scores_b = [], []
        per_example = []

        for i, instruction in enumerate(instructions):
            # Generate from both models
            response_a = self._generate(
                self.model_a, self.tokenizer_a, instruction, max_new_tokens
            )
            response_b = self._generate(
                self.model_b, self.tokenizer_b, instruction, max_new_tokens
            )

            # Judge
            if self.judge:
                result = self.judge.compare_pairwise(
                    instruction, response_a, response_b
                )
                score_a = result.score_a
                score_b = result.score_b
            else:
                # Fallback: use length as a rough proxy (for testing)
                score_a = min(10, len(response_a) / 50)
                score_b = min(10, len(response_b) / 50)

            scores_a.append(score_a)
            scores_b.append(score_b)

            per_example.append({
                "instruction": instruction,
                "response_a": response_a,
                "response_b": response_b,
                "score_a": score_a,
                "score_b": score_b,
                "reference": references[i] if references and i < len(references) else None,
            })

        return self._compute_results(scores_a, scores_b, per_example)

    def compare_with_metrics(
        self,
        instructions: List[str],
        references: List[str],
        metric_fn=None,
        max_new_tokens: int = 256,
    ) -> ABResult:
        """Compare two models using automated metrics.

        Args:
            instructions: List of instructions/prompts.
            references: Reference outputs.
            metric_fn: Custom metric function(prediction, reference) -> float.
            max_new_tokens: Max tokens to generate.

        Returns:
            ABResult with comparison statistics.
        """
        scores_a, scores_b = [], []
        per_example = []

        for i, instruction in enumerate(instructions):
            response_a = self._generate(
                self.model_a, self.tokenizer_a, instruction, max_new_tokens
            )
            response_b = self._generate(
                self.model_b, self.tokenizer_b, instruction, max_new_tokens
            )

            reference = references[i]

            if metric_fn:
                score_a = metric_fn(response_a, reference)
                score_b = metric_fn(response_b, reference)
            else:
                score_a = self._simple_overlap_score(response_a, reference)
                score_b = self._simple_overlap_score(response_b, reference)

            scores_a.append(score_a)
            scores_b.append(score_b)

            per_example.append({
                "instruction": instruction,
                "response_a": response_a,
                "response_b": response_b,
                "reference": reference,
                "score_a": score_a,
                "score_b": score_b,
            })

        return self._compute_results(scores_a, scores_b, per_example)

    def compare_from_predictions(
        self,
        scores_a: List[float],
        scores_b: List[float],
    ) -> ABResult:
        """Compare using pre-computed scores.

        Args:
            scores_a: Scores for model A.
            scores_b: Scores for model B.

        Returns:
            ABResult with statistical test results.
        """
        return self._compute_results(scores_a, scores_b, [])

    def _compute_results(
        self,
        scores_a: List[float],
        scores_b: List[float],
        per_example: List[Dict[str, Any]],
    ) -> ABResult:
        """Compute comparison statistics with Wilcoxon test."""
        scores_a = np.array(scores_a)
        scores_b = np.array(scores_b)

        wins_a = int(np.sum(scores_a > scores_b))
        wins_b = int(np.sum(scores_b > scores_a))
        ties = int(np.sum(scores_a == scores_b))

        # Wilcoxon signed-rank test
        p_value = 1.0
        try:
            from scipy.stats import wilcoxon

            differences = scores_a - scores_b
            non_zero = differences[differences != 0]
            if len(non_zero) >= 10:
                stat, p_value = wilcoxon(non_zero)
            else:
                logger.warning(
                    "insufficient_data_for_wilcoxon",
                    non_zero_pairs=len(non_zero),
                )
        except ImportError:
            logger.warning("scipy_not_available", msg="Cannot perform Wilcoxon test")
        except Exception as e:
            logger.warning("wilcoxon_error", error=str(e))

        significant = p_value < self.significance_level

        # Effect size (Cohen's d)
        diff = scores_a - scores_b
        effect_size = float(np.mean(diff) / np.std(diff)) if np.std(diff) > 0 else 0.0

        # Determine winner
        if not significant:
            winner = "tie"
        elif np.mean(scores_a) > np.mean(scores_b):
            winner = "model_a"
        else:
            winner = "model_b"

        result = ABResult(
            model_a_name=self.model_a_name,
            model_b_name=self.model_b_name,
            num_examples=len(scores_a),
            model_a_wins=wins_a,
            model_b_wins=wins_b,
            ties=ties,
            model_a_avg_score=float(np.mean(scores_a)),
            model_b_avg_score=float(np.mean(scores_b)),
            p_value=float(p_value),
            statistically_significant=significant,
            effect_size=effect_size,
            winner=winner,
            per_example=per_example,
        )

        logger.info("ab_comparison_complete", **result.summary())
        return result

    def _generate(self, model, tokenizer, prompt: str, max_new_tokens: int) -> str:
        """Generate text from a model."""
        import torch

        model.eval()
        inputs = tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=1024,
        ).to(model.device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )

        return tokenizer.decode(
            outputs[0][inputs.input_ids.shape[1]:],
            skip_special_tokens=True,
        )

    @staticmethod
    def _simple_overlap_score(prediction: str, reference: str) -> float:
        """Compute simple token overlap score as a fallback metric."""
        pred_tokens = set(prediction.lower().split())
        ref_tokens = set(reference.lower().split())
        if not ref_tokens:
            return 0.0
        overlap = len(pred_tokens & ref_tokens)
        return overlap / len(ref_tokens)

    def save_results(self, result: ABResult, output_path: str) -> None:
        """Save comparison results to JSON."""
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(result.summary(), f, indent=2)
        logger.info("ab_results_saved", path=str(path))
