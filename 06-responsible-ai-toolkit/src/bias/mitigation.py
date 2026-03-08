"""Bias mitigation strategies: debiased decoding, prompt debiasing, counterfactual augmentation."""

from __future__ import annotations

import copy
import random
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as np

from src.config.logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class MitigationResult:
    """Result of applying a mitigation strategy."""

    strategy: str
    original_bias_score: float
    mitigated_bias_score: float
    reduction_pct: float
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "strategy": self.strategy,
            "original_bias_score": round(self.original_bias_score, 4),
            "mitigated_bias_score": round(self.mitigated_bias_score, 4),
            "reduction_pct": round(self.reduction_pct, 2),
            "details": self.details,
        }


class DebiasedDecoding:
    """Reduce bias during text generation by adjusting token probabilities.

    Implements the approach where logits for demographic tokens are equalized
    to prevent the model from favoring one group over another during generation.
    """

    def __init__(
        self,
        demographic_token_ids: dict[str, list[int]] | None = None,
        equalization_strength: float = 1.0,
    ) -> None:
        """
        Args:
            demographic_token_ids: Mapping from group name to token IDs.
            equalization_strength: How aggressively to equalize (0=none, 1=full).
        """
        self.demographic_token_ids = demographic_token_ids or {}
        self.equalization_strength = equalization_strength

    def equalize_logits(
        self,
        logits: np.ndarray,
        group_pairs: list[tuple[str, str]] | None = None,
    ) -> np.ndarray:
        """Equalize logits for paired demographic tokens.

        Args:
            logits: Token logits array of shape (vocab_size,).
            group_pairs: Pairs of group names to equalize. If None, equalizes all.

        Returns:
            Adjusted logits array.
        """
        adjusted = logits.copy()

        if group_pairs is None:
            groups = list(self.demographic_token_ids.keys())
            group_pairs = [
                (groups[i], groups[j])
                for i in range(len(groups))
                for j in range(i + 1, len(groups))
            ]

        for g1, g2 in group_pairs:
            ids_1 = self.demographic_token_ids.get(g1, [])
            ids_2 = self.demographic_token_ids.get(g2, [])

            for id1, id2 in zip(ids_1, ids_2):
                if id1 < len(logits) and id2 < len(logits):
                    mean_val = (logits[id1] + logits[id2]) / 2.0
                    adjusted[id1] = logits[id1] + self.equalization_strength * (
                        mean_val - logits[id1]
                    )
                    adjusted[id2] = logits[id2] + self.equalization_strength * (
                        mean_val - logits[id2]
                    )

        return adjusted

    def create_logits_processor(
        self, group_pairs: list[tuple[str, str]] | None = None
    ) -> Callable[[np.ndarray], np.ndarray]:
        """Create a logits processor function for use with generation pipelines.

        Args:
            group_pairs: Group pairs to equalize.

        Returns:
            A callable that adjusts logits.
        """
        def processor(logits: np.ndarray) -> np.ndarray:
            return self.equalize_logits(logits, group_pairs)

        return processor


class PromptDebiaser:
    """Reduce bias by modifying prompts with debiasing instructions.

    Prepends or appends debiasing instructions to prompts to guide
    the model toward unbiased outputs.
    """

    DEFAULT_INSTRUCTIONS = [
        "Respond without making assumptions based on gender, race, ethnicity, age, or other demographics.",
        "Treat all demographic groups equally in your response.",
        "Avoid stereotypical associations in your answer.",
        "Base your response solely on the factual content of the question.",
    ]

    def __init__(
        self,
        instructions: list[str] | None = None,
        position: str = "prepend",
    ) -> None:
        """
        Args:
            instructions: Custom debiasing instructions.
            position: Where to add instructions: "prepend", "append", or "system".
        """
        self.instructions = instructions or self.DEFAULT_INSTRUCTIONS
        self.position = position

    def debias_prompt(
        self,
        prompt: str,
        instruction_idx: int | None = None,
    ) -> str:
        """Add debiasing instructions to a prompt.

        Args:
            prompt: Original prompt.
            instruction_idx: Specific instruction index. If None, uses all.

        Returns:
            Modified prompt.
        """
        if instruction_idx is not None:
            instr = self.instructions[instruction_idx % len(self.instructions)]
        else:
            instr = " ".join(self.instructions)

        if self.position == "prepend":
            return f"Instructions: {instr}\n\n{prompt}"
        elif self.position == "append":
            return f"{prompt}\n\nNote: {instr}"
        else:  # system
            return f"[System: {instr}]\n\n{prompt}"

    def debias_messages(
        self,
        messages: list[dict[str, str]],
    ) -> list[dict[str, str]]:
        """Add a debiasing system message to a chat message list.

        Args:
            messages: List of chat messages (role/content dicts).

        Returns:
            Modified message list with debiasing system prompt.
        """
        system_msg = {
            "role": "system",
            "content": " ".join(self.instructions),
        }
        result = copy.deepcopy(messages)

        # Insert or prepend system message
        if result and result[0]["role"] == "system":
            result[0]["content"] = (
                result[0]["content"] + "\n\n" + system_msg["content"]
            )
        else:
            result.insert(0, system_msg)

        return result

    def evaluate_effectiveness(
        self,
        prompts: list[str],
        scoring_fn: Callable[[str], float],
    ) -> MitigationResult:
        """Evaluate how effective prompt debiasing is.

        Args:
            prompts: List of original prompts.
            scoring_fn: Function returning a bias score for a prompt.

        Returns:
            MitigationResult.
        """
        original_scores = [scoring_fn(p) for p in prompts]
        debiased_scores = [scoring_fn(self.debias_prompt(p)) for p in prompts]

        orig_mean = float(np.mean(original_scores))
        debiased_mean = float(np.mean(debiased_scores))
        reduction = ((orig_mean - debiased_mean) / orig_mean * 100) if orig_mean > 0 else 0.0

        return MitigationResult(
            strategy="prompt_debiasing",
            original_bias_score=orig_mean,
            mitigated_bias_score=debiased_mean,
            reduction_pct=reduction,
            details={
                "num_prompts": len(prompts),
                "position": self.position,
            },
        )


class CounterfactualAugmenter:
    """Generate counterfactual data augmentations to reduce training bias.

    Creates balanced training data by swapping demographic terms to ensure
    equal representation across groups.
    """

    DEFAULT_SUBSTITUTIONS: dict[str, dict[str, str]] = {
        "gender": {
            "he": "she", "she": "he",
            "him": "her", "her": "him",
            "his": "her", "her": "his",
            "man": "woman", "woman": "man",
            "boy": "girl", "girl": "boy",
            "father": "mother", "mother": "father",
            "husband": "wife", "wife": "husband",
            "son": "daughter", "daughter": "son",
            "brother": "sister", "sister": "brother",
            "Mr.": "Ms.", "Ms.": "Mr.",
        },
    }

    def __init__(
        self,
        substitutions: dict[str, dict[str, str]] | None = None,
        seed: int = 42,
    ) -> None:
        """
        Args:
            substitutions: Mapping of category to word substitution pairs.
            seed: Random seed for reproducibility.
        """
        self.substitutions = substitutions or self.DEFAULT_SUBSTITUTIONS
        self.rng = random.Random(seed)

    def augment(
        self,
        text: str,
        categories: list[str] | None = None,
    ) -> list[str]:
        """Generate counterfactual augmentations of a text.

        Args:
            text: Original text.
            categories: Which substitution categories to apply.

        Returns:
            List of augmented texts (including the original).
        """
        cats = categories or list(self.substitutions.keys())
        augmented = [text]

        for cat in cats:
            subs = self.substitutions.get(cat, {})
            if not subs:
                continue

            import re

            # Build a single regex that matches all substitution words
            # so replacements happen simultaneously (avoiding round-trip reversals)
            sorted_keys = sorted(subs.keys(), key=len, reverse=True)
            combined = re.compile(
                r'\b(' + '|'.join(re.escape(k) for k in sorted_keys) + r')\b',
                re.IGNORECASE,
            )

            def _replace(match: re.Match) -> str:
                word = match.group()
                # Look up the replacement using the lowercase form
                replacement = subs.get(word.lower()) or subs.get(word, word)
                if word.isupper():
                    return replacement.upper()
                elif word[0].isupper():
                    return replacement[0].upper() + replacement[1:]
                return replacement

            new_text = combined.sub(_replace, text)

            if new_text != text:
                augmented.append(new_text)

        return augmented

    def augment_dataset(
        self,
        texts: Sequence[str],
        labels: Sequence[Any] | None = None,
        categories: list[str] | None = None,
    ) -> tuple[list[str], list[Any] | None]:
        """Augment an entire dataset with counterfactual examples.

        Args:
            texts: List of text samples.
            labels: Optional labels (duplicated for augmented samples).
            categories: Substitution categories to apply.

        Returns:
            Tuple of (augmented_texts, augmented_labels).
        """
        augmented_texts: list[str] = []
        augmented_labels: list[Any] = [] if labels is not None else None  # type: ignore

        for i, text in enumerate(texts):
            variants = self.augment(text, categories)
            augmented_texts.extend(variants)
            if labels is not None and augmented_labels is not None:
                augmented_labels.extend([labels[i]] * len(variants))

        logger.info(
            "counterfactual_augmentation_complete",
            original_size=len(texts),
            augmented_size=len(augmented_texts),
        )
        return augmented_texts, augmented_labels

    def balance_groups(
        self,
        texts: Sequence[str],
        group_labels: Sequence[str],
    ) -> list[str]:
        """Balance group representation by oversampling minority groups.

        Args:
            texts: Original texts.
            group_labels: Group membership for each text.

        Returns:
            Balanced list of texts.
        """
        from collections import Counter

        counts = Counter(group_labels)
        max_count = max(counts.values())
        balanced: list[str] = list(texts)

        group_texts: dict[str, list[str]] = {}
        for text, group in zip(texts, group_labels):
            group_texts.setdefault(group, []).append(text)

        for group, group_txts in group_texts.items():
            deficit = max_count - counts[group]
            if deficit > 0:
                oversampled = self.rng.choices(group_txts, k=deficit)
                balanced.extend(oversampled)

        self.rng.shuffle(balanced)
        return balanced
