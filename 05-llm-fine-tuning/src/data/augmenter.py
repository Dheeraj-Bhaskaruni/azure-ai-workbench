"""Data augmentation: paraphrasing, backtranslation, and context perturbation.

Techniques to expand training data diversity while preserving semantic meaning.
"""

from __future__ import annotations

import random
import re
from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, List, Optional

from datasets import Dataset

from src.config.logging_config import get_logger

logger = get_logger(__name__)


class BaseAugmenter(ABC):
    """Base class for data augmentation strategies."""

    @abstractmethod
    def augment(self, example: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Generate augmented versions of an example.

        Args:
            example: Original example dict.

        Returns:
            List of augmented examples (may include the original).
        """
        ...

    def augment_dataset(
        self,
        dataset: Dataset,
        num_augmentations: int = 1,
        keep_original: bool = True,
        num_proc: int = 4,
    ) -> Dataset:
        """Apply augmentation to an entire dataset.

        Args:
            dataset: Input dataset.
            num_augmentations: Number of augmented versions per example.
            keep_original: Whether to include original examples.
            num_proc: Number of parallel workers.

        Returns:
            Augmented dataset.
        """
        augmented_examples = []

        for example in dataset:
            if keep_original:
                augmented_examples.append(example)

            try:
                new_examples = self.augment(example)
                augmented_examples.extend(new_examples[:num_augmentations])
            except Exception as e:
                logger.warning("augmentation_error", error=str(e))
                continue

        logger.info(
            "augmentation_complete",
            original=len(dataset),
            augmented=len(augmented_examples),
            augmenter=self.__class__.__name__,
        )
        return Dataset.from_list(augmented_examples)


class ParaphraseAugmenter(BaseAugmenter):
    """Augment by paraphrasing instructions or responses using an LLM.

    Uses a language model to generate semantically equivalent but
    lexically different versions of text.
    """

    PARAPHRASE_PROMPT = (
        "Paraphrase the following text while preserving its exact meaning. "
        "Use different words and sentence structure:\n\n"
        "Original: {text}\n\n"
        "Paraphrase:"
    )

    def __init__(
        self,
        llm_client=None,
        target_columns: Optional[List[str]] = None,
        temperature: float = 0.7,
    ):
        """Initialize paraphrase augmenter.

        Args:
            llm_client: LLM client for generation.
            target_columns: Columns to paraphrase (default: instruction).
            temperature: Generation temperature.
        """
        self.llm_client = llm_client
        self.target_columns = target_columns or ["instruction"]
        self.temperature = temperature

    def augment(self, example: Dict[str, Any]) -> List[Dict[str, Any]]:
        if not self.llm_client:
            return [self._rule_based_paraphrase(example)]

        augmented = dict(example)
        for col in self.target_columns:
            if col in augmented and augmented[col]:
                prompt = self.PARAPHRASE_PROMPT.format(text=augmented[col])
                paraphrased = self.llm_client.generate(
                    prompt, temperature=self.temperature, max_tokens=512
                ).strip()
                augmented[col] = paraphrased

        augmented["_augmentation"] = "paraphrase"
        return [augmented]

    def _rule_based_paraphrase(self, example: Dict[str, Any]) -> Dict[str, Any]:
        """Simple rule-based paraphrase as fallback when no LLM is available."""
        augmented = dict(example)

        for col in self.target_columns:
            if col in augmented and isinstance(augmented[col], str):
                text = augmented[col]
                # Simple word-level perturbations
                text = self._synonym_replacement(text)
                augmented[col] = text

        augmented["_augmentation"] = "rule_based_paraphrase"
        return augmented

    @staticmethod
    def _synonym_replacement(text: str) -> str:
        """Replace common words with synonyms."""
        replacements = {
            "create": "generate",
            "write": "compose",
            "explain": "describe",
            "provide": "supply",
            "list": "enumerate",
            "show": "demonstrate",
            "find": "locate",
            "build": "construct",
            "make": "produce",
            "use": "utilize",
            "help": "assist",
            "give": "provide",
            "tell": "inform",
            "good": "excellent",
            "bad": "poor",
            "big": "large",
            "small": "tiny",
            "fast": "rapid",
            "important": "crucial",
            "different": "distinct",
        }

        words = text.split()
        new_words = []
        for word in words:
            lower = word.lower()
            if lower in replacements and random.random() < 0.3:
                replacement = replacements[lower]
                # Preserve capitalization
                if word[0].isupper():
                    replacement = replacement.capitalize()
                new_words.append(replacement)
            else:
                new_words.append(word)
        return " ".join(new_words)


class BacktranslationAugmenter(BaseAugmenter):
    """Augment by translating to another language and back.

    Uses a translation model or API to paraphrase through
    round-trip translation.
    """

    def __init__(
        self,
        translation_client=None,
        pivot_languages: Optional[List[str]] = None,
        target_columns: Optional[List[str]] = None,
    ):
        """Initialize backtranslation augmenter.

        Args:
            translation_client: Translation API client.
            pivot_languages: Languages for round-trip translation.
            target_columns: Columns to backtranslate.
        """
        self.translation_client = translation_client
        self.pivot_languages = pivot_languages or ["fr", "de", "es"]
        self.target_columns = target_columns or ["instruction"]

    def augment(self, example: Dict[str, Any]) -> List[Dict[str, Any]]:
        augmented_list = []

        for lang in self.pivot_languages:
            try:
                augmented = dict(example)
                for col in self.target_columns:
                    if col in augmented and augmented[col]:
                        original = augmented[col]
                        if self.translation_client:
                            translated = self.translation_client.translate(
                                original, source="en", target=lang
                            )
                            back_translated = self.translation_client.translate(
                                translated, source=lang, target="en"
                            )
                            augmented[col] = back_translated
                        else:
                            # Fallback: shuffle sentence order for multi-sentence text
                            augmented[col] = self._sentence_shuffle(original)

                augmented["_augmentation"] = f"backtranslation_{lang}"
                augmented_list.append(augmented)

            except Exception as e:
                logger.warning(
                    "backtranslation_error", language=lang, error=str(e)
                )

        return augmented_list

    @staticmethod
    def _sentence_shuffle(text: str) -> str:
        """Fallback: rearrange sentences as a simple perturbation."""
        sentences = re.split(r'(?<=[.!?])\s+', text)
        if len(sentences) <= 1:
            return text
        # Swap adjacent sentences
        result = list(sentences)
        for i in range(0, len(result) - 1, 2):
            result[i], result[i + 1] = result[i + 1], result[i]
        return " ".join(result)


class ContextPerturbationAugmenter(BaseAugmenter):
    """Augment by perturbing the context/input while keeping instruction and output.

    Techniques include:
    - Adding irrelevant context (noise injection)
    - Reordering context elements
    - Removing optional context
    - Adding emphasis or constraints
    """

    PERTURBATION_PREFIXES = [
        "Given the following context, ",
        "Based on this information, ",
        "Considering the details below, ",
        "With the context provided, ",
        "Using the information given, ",
    ]

    NOISE_CONTEXTS = [
        "Note: The response should be well-structured.",
        "Important: Consider edge cases in your response.",
        "Hint: Think step by step.",
        "Context: This is part of a larger project.",
        "Background: This task requires careful attention to detail.",
    ]

    def __init__(
        self,
        perturbation_types: Optional[List[str]] = None,
        instruction_column: str = "instruction",
        input_column: str = "input",
        output_column: str = "output",
    ):
        self.perturbation_types = perturbation_types or [
            "add_noise",
            "add_prefix",
            "remove_context",
            "add_emphasis",
        ]
        self.instruction_column = instruction_column
        self.input_column = input_column
        self.output_column = output_column

    def augment(self, example: Dict[str, Any]) -> List[Dict[str, Any]]:
        augmented_list = []

        for ptype in self.perturbation_types:
            augmented = dict(example)

            if ptype == "add_noise":
                augmented = self._add_noise_context(augmented)
            elif ptype == "add_prefix":
                augmented = self._add_prefix(augmented)
            elif ptype == "remove_context":
                augmented = self._remove_context(augmented)
            elif ptype == "add_emphasis":
                augmented = self._add_emphasis(augmented)

            augmented["_augmentation"] = f"context_perturbation_{ptype}"
            augmented_list.append(augmented)

        return augmented_list

    def _add_noise_context(self, example: Dict[str, Any]) -> Dict[str, Any]:
        """Add irrelevant but harmless context."""
        noise = random.choice(self.NOISE_CONTEXTS)
        instruction = example.get(self.instruction_column, "")
        example[self.instruction_column] = f"{noise}\n\n{instruction}"
        return example

    def _add_prefix(self, example: Dict[str, Any]) -> Dict[str, Any]:
        """Add a contextual prefix to the instruction."""
        prefix = random.choice(self.PERTURBATION_PREFIXES)
        instruction = example.get(self.instruction_column, "")
        # Lowercase first char of instruction if prefix is added
        if instruction and instruction[0].isupper():
            instruction = instruction[0].lower() + instruction[1:]
        example[self.instruction_column] = prefix + instruction
        return example

    def _remove_context(self, example: Dict[str, Any]) -> Dict[str, Any]:
        """Remove optional input/context field."""
        example[self.input_column] = ""
        return example

    def _add_emphasis(self, example: Dict[str, Any]) -> Dict[str, Any]:
        """Add emphasis phrases to the instruction."""
        emphasis_phrases = [
            "Please be detailed and thorough.",
            "Make sure to be concise.",
            "Provide a comprehensive answer.",
            "Focus on accuracy.",
        ]
        instruction = example.get(self.instruction_column, "")
        emphasis = random.choice(emphasis_phrases)
        example[self.instruction_column] = f"{instruction} {emphasis}"
        return example


def create_augmentation_pipeline(
    augmenters: List[BaseAugmenter],
    num_augmentations_per_step: int = 1,
    keep_original: bool = True,
) -> Callable[[Dataset], Dataset]:
    """Create a composable augmentation pipeline.

    Args:
        augmenters: List of augmenters to apply sequentially.
        num_augmentations_per_step: Augmentations per step.
        keep_original: Whether to keep original examples.

    Returns:
        Function that augments a dataset.
    """

    def pipeline(dataset: Dataset) -> Dataset:
        current = dataset
        for augmenter in augmenters:
            current = augmenter.augment_dataset(
                current,
                num_augmentations=num_augmentations_per_step,
                keep_original=keep_original,
            )
        return current

    return pipeline
