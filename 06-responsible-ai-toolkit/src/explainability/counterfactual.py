"""Counterfactual explanation generation: find minimum edit counterfactuals."""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from src.config.logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class Counterfactual:
    """A single counterfactual explanation."""

    original_text: str
    counterfactual_text: str
    original_class: int
    counterfactual_class: int
    original_score: float
    counterfactual_score: float
    edit_distance: int
    changed_tokens: list[tuple[str, str]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "original_text": self.original_text,
            "counterfactual_text": self.counterfactual_text,
            "original_class": self.original_class,
            "counterfactual_class": self.counterfactual_class,
            "original_score": round(self.original_score, 4),
            "counterfactual_score": round(self.counterfactual_score, 4),
            "edit_distance": self.edit_distance,
            "changed_tokens": self.changed_tokens,
        }


@dataclass
class CounterfactualResult:
    """Collection of counterfactual explanations for a single input."""

    original_text: str
    original_class: int
    counterfactuals: list[Counterfactual] = field(default_factory=list)

    @property
    def min_edit_counterfactual(self) -> Counterfactual | None:
        if not self.counterfactuals:
            return None
        return min(self.counterfactuals, key=lambda c: c.edit_distance)

    def to_dict(self) -> dict[str, Any]:
        return {
            "original_text": self.original_text,
            "original_class": self.original_class,
            "num_counterfactuals": len(self.counterfactuals),
            "min_edit_distance": (
                self.min_edit_counterfactual.edit_distance
                if self.min_edit_counterfactual
                else None
            ),
            "counterfactuals": [c.to_dict() for c in self.counterfactuals[:5]],
        }


class CounterfactualGenerator:
    """Generate minimum-edit counterfactual explanations.

    Finds the smallest changes to an input that flip the model's prediction,
    helping users understand decision boundaries.
    """

    def __init__(
        self,
        predict_fn: Callable[[list[str]], np.ndarray],
        replacement_candidates: dict[str, list[str]] | None = None,
        max_changes: int = 3,
        beam_width: int = 10,
    ) -> None:
        """
        Args:
            predict_fn: Function that takes texts and returns (N, num_classes) probs.
            replacement_candidates: Mapping of words to replacement options.
            max_changes: Maximum number of token changes to try.
            beam_width: Number of candidates to keep at each step.
        """
        self.predict_fn = predict_fn
        self.replacement_candidates = replacement_candidates or {}
        self.max_changes = max_changes
        self.beam_width = beam_width

    def _get_replacements(self, word: str) -> list[str]:
        """Get candidate replacements for a word."""
        # Check user-provided candidates
        if word.lower() in self.replacement_candidates:
            return self.replacement_candidates[word.lower()]

        # Default: negation and removal strategies
        candidates = []

        # Negation insertion
        negation_words = {"not", "never", "no", "none", "neither", "nor", "nobody"}
        if word.lower() not in negation_words:
            candidates.append(f"not {word}")

        # Antonym-style replacements for common sentiment words
        antonyms = {
            "good": ["bad", "poor", "terrible"],
            "bad": ["good", "great", "excellent"],
            "great": ["terrible", "awful", "poor"],
            "terrible": ["great", "wonderful", "excellent"],
            "love": ["hate", "dislike"],
            "hate": ["love", "like", "enjoy"],
            "happy": ["sad", "unhappy", "miserable"],
            "sad": ["happy", "joyful", "cheerful"],
            "beautiful": ["ugly", "hideous"],
            "ugly": ["beautiful", "lovely"],
            "fast": ["slow"],
            "slow": ["fast", "quick"],
            "smart": ["dumb", "foolish"],
            "easy": ["hard", "difficult"],
            "hard": ["easy", "simple"],
            "safe": ["dangerous", "unsafe"],
            "dangerous": ["safe", "harmless"],
            "positive": ["negative"],
            "negative": ["positive"],
            "always": ["never"],
            "never": ["always"],
        }
        if word.lower() in antonyms:
            candidates.extend(antonyms[word.lower()])

        # Remove the word
        candidates.append("")

        return candidates

    def generate(
        self,
        text: str,
        target_class: int | None = None,
    ) -> CounterfactualResult:
        """Find minimum-edit counterfactuals for the given text.

        Uses beam search over single-token replacements to find texts that
        change the model's prediction with minimal edits.

        Args:
            text: Input text.
            target_class: Desired counterfactual class. If None, any different class.

        Returns:
            CounterfactualResult with found counterfactuals.
        """
        orig_probs = self.predict_fn([text])
        if orig_probs.ndim == 1:
            orig_probs = orig_probs.reshape(1, -1)
        orig_class = int(np.argmax(orig_probs[0]))
        orig_score = float(orig_probs[0][orig_class])

        tokens = text.split()
        result = CounterfactualResult(
            original_text=text,
            original_class=orig_class,
        )

        # Beam search over edits
        # Candidate: (edited_tokens, changed_positions, changes_list)
        beam: list[tuple[list[str], set[int], list[tuple[str, str]]]] = [
            (list(tokens), set(), [])
        ]

        for num_edits in range(1, self.max_changes + 1):
            next_beam: list[tuple[list[str], set[int], list[tuple[str, str]], float]] = []

            for current_tokens, changed_pos, changes in beam:
                for pos in range(len(current_tokens)):
                    if pos in changed_pos:
                        continue

                    original_word = current_tokens[pos]
                    replacements = self._get_replacements(original_word)

                    for replacement in replacements:
                        new_tokens = list(current_tokens)
                        new_tokens[pos] = replacement
                        new_text = " ".join(t for t in new_tokens if t)

                        try:
                            new_probs = self.predict_fn([new_text])
                            if new_probs.ndim == 1:
                                new_probs = new_probs.reshape(1, -1)
                        except Exception:
                            continue

                        new_class = int(np.argmax(new_probs[0]))
                        new_score = float(new_probs[0][new_class])

                        new_changes = changes + [(original_word, replacement)]
                        new_changed = changed_pos | {pos}

                        flipped = (
                            (target_class is not None and new_class == target_class)
                            or (target_class is None and new_class != orig_class)
                        )

                        if flipped:
                            cf = Counterfactual(
                                original_text=text,
                                counterfactual_text=new_text,
                                original_class=orig_class,
                                counterfactual_class=new_class,
                                original_score=orig_score,
                                counterfactual_score=new_score,
                                edit_distance=len(new_changes),
                                changed_tokens=new_changes,
                            )
                            result.counterfactuals.append(cf)

                        # Score for beam: how close to flipping
                        target_idx = target_class if target_class is not None else (1 - orig_class)
                        if target_idx < new_probs.shape[1]:
                            flip_score = float(new_probs[0][target_idx])
                        else:
                            flip_score = 0.0

                        next_beam.append(
                            (new_tokens, new_changed, new_changes, flip_score)
                        )

            # Keep top-k candidates by flip_score
            next_beam.sort(key=lambda x: x[3], reverse=True)
            beam = [
                (tokens, changed, changes)
                for tokens, changed, changes, _ in next_beam[: self.beam_width]
            ]

            if not beam:
                break

        # Sort counterfactuals by edit distance
        result.counterfactuals.sort(key=lambda c: (c.edit_distance, -c.counterfactual_score))

        logger.info(
            "counterfactual_generation_complete",
            original_class=orig_class,
            num_found=len(result.counterfactuals),
        )
        return result

    def generate_batch(
        self,
        texts: list[str],
        target_class: int | None = None,
    ) -> list[CounterfactualResult]:
        """Generate counterfactuals for multiple texts.

        Args:
            texts: List of input texts.
            target_class: Desired target class.

        Returns:
            List of CounterfactualResult.
        """
        return [self.generate(text, target_class) for text in texts]
