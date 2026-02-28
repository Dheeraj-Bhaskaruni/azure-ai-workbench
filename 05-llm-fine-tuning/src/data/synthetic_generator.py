"""Synthetic data generation using self-instruct, evol-instruct, and backtranslation.

Generates high-quality instruction-following datasets from seed examples
using LLM-powered generation techniques.
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Callable

from datasets import Dataset

from src.config.logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class GenerationConfig:
    """Configuration for synthetic data generation."""

    model_name: str = "gpt-4"
    temperature: float = 0.7
    max_tokens: int = 2048
    top_p: float = 0.95
    num_samples: int = 1000
    batch_size: int = 10
    seed: int = 42
    output_path: Optional[str] = None
    max_retries: int = 3
    deduplicate: bool = True
    quality_filter: bool = True
    min_instruction_length: int = 10
    min_response_length: int = 50


@dataclass
class SeedExample:
    """A seed instruction-response pair for generation."""

    instruction: str
    input: str = ""
    output: str = ""
    category: str = "general"


class LLMClient:
    """LLM client for generation. Supports OpenAI, Anthropic (Claude), and compatible APIs.

    Provider is auto-detected from the model name:
    - Models starting with "claude" use the Anthropic SDK
    - All others use the OpenAI SDK (supports OpenAI, local servers, etc.)

    You can also force a provider by passing provider="anthropic" or provider="openai".
    """

    def __init__(
        self,
        model_name: str,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        provider: Optional[str] = None,
    ):
        self.model_name = model_name
        self.api_key = api_key
        self.base_url = base_url
        self.provider = provider or self._detect_provider(model_name)
        self._client = None

    @staticmethod
    def _detect_provider(model_name: str) -> str:
        if model_name.startswith("claude"):
            return "anthropic"
        return "openai"

    def _get_client(self):
        if self._client is None:
            if self.provider == "anthropic":
                try:
                    import anthropic
                    kwargs = {}
                    if self.api_key:
                        kwargs["api_key"] = self.api_key
                    if self.base_url:
                        kwargs["base_url"] = self.base_url
                    self._client = anthropic.Anthropic(**kwargs)
                except ImportError:
                    raise ImportError(
                        "anthropic package required for Claude models. "
                        "Install with: pip install anthropic"
                    )
            else:
                try:
                    import openai
                    kwargs = {}
                    if self.api_key:
                        kwargs["api_key"] = self.api_key
                    if self.base_url:
                        kwargs["base_url"] = self.base_url
                    self._client = openai.OpenAI(**kwargs)
                except ImportError:
                    raise ImportError(
                        "openai package required for OpenAI models. "
                        "Install with: pip install openai"
                    )
        return self._client

    def generate(
        self,
        prompt: str,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        top_p: float = 0.95,
    ) -> str:
        """Generate text from the LLM."""
        client = self._get_client()

        if self.provider == "anthropic":
            response = client.messages.create(
                model=self.model_name,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                messages=[{"role": "user", "content": prompt}],
            )
            return response.content[0].text
        else:
            response = client.chat.completions.create(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                max_tokens=max_tokens,
                top_p=top_p,
            )
            return response.choices[0].message.content


class SelfInstructGenerator:
    """Self-Instruct: generate new instructions from seed examples.

    Based on Wang et al. (2023) - Self-Instruct.
    """

    GENERATION_PROMPT = """You are an expert at creating diverse, high-quality instruction-response pairs for training AI assistants.

Here are some example instruction-response pairs:

{seed_examples}

Generate {num_new} new, diverse instruction-response pairs that are:
1. Different from the examples above
2. Varied in topic, complexity, and format
3. Clear and unambiguous
4. Practically useful

Format each pair as:
###INSTRUCTION###
[instruction text]
###INPUT###
[optional input context, leave empty if not needed]
###OUTPUT###
[detailed response]
###END###
"""

    def __init__(self, config: GenerationConfig, client: Optional[LLMClient] = None):
        self.config = config
        self.client = client or LLMClient(config.model_name)
        self.generated: List[Dict[str, str]] = []

    def generate(
        self,
        seed_examples: List[SeedExample],
        num_instructions: Optional[int] = None,
    ) -> Dataset:
        """Generate new instruction-response pairs using self-instruct.

        Args:
            seed_examples: Seed examples to bootstrap from.
            num_instructions: Number of instructions to generate.

        Returns:
            Dataset with generated instruction-response pairs.
        """
        num_instructions = num_instructions or self.config.num_samples
        logger.info("self_instruct_start", target=num_instructions)

        all_examples = list(seed_examples)
        generated = []
        random.seed(self.config.seed)

        while len(generated) < num_instructions:
            # Sample seed examples for the prompt
            sample_size = min(5, len(all_examples))
            sampled = random.sample(all_examples, sample_size)

            seed_text = "\n\n".join(
                f"Instruction: {ex.instruction}\n"
                f"Input: {ex.input}\n"
                f"Output: {ex.output}"
                for ex in sampled
            )

            batch_size = min(
                self.config.batch_size,
                num_instructions - len(generated),
            )

            prompt = self.GENERATION_PROMPT.format(
                seed_examples=seed_text,
                num_new=batch_size,
            )

            try:
                response = self.client.generate(
                    prompt,
                    temperature=self.config.temperature,
                    max_tokens=self.config.max_tokens,
                    top_p=self.config.top_p,
                )

                new_examples = self._parse_response(response)
                for ex in new_examples:
                    if self._validate_example(ex):
                        generated.append(ex)
                        all_examples.append(
                            SeedExample(
                                instruction=ex["instruction"],
                                input=ex.get("input", ""),
                                output=ex["output"],
                            )
                        )

                logger.info("self_instruct_batch", generated=len(generated))

            except Exception as e:
                logger.warning("self_instruct_error", error=str(e))
                continue

        if self.config.deduplicate:
            generated = self._deduplicate(generated)

        self.generated = generated[:num_instructions]
        return Dataset.from_list(self.generated)

    def _parse_response(self, response: str) -> List[Dict[str, str]]:
        """Parse LLM response into instruction-response pairs."""
        examples = []
        blocks = response.split("###INSTRUCTION###")

        for block in blocks[1:]:
            try:
                parts = {}
                if "###INPUT###" in block:
                    instr_part, rest = block.split("###INPUT###", 1)
                    parts["instruction"] = instr_part.strip()
                    if "###OUTPUT###" in rest:
                        input_part, rest2 = rest.split("###OUTPUT###", 1)
                        parts["input"] = input_part.strip()
                        if "###END###" in rest2:
                            output_part = rest2.split("###END###")[0]
                        else:
                            output_part = rest2
                        parts["output"] = output_part.strip()
                    else:
                        continue
                else:
                    continue

                if parts.get("instruction") and parts.get("output"):
                    examples.append(parts)
            except (ValueError, IndexError):
                continue

        return examples

    def _validate_example(self, example: Dict[str, str]) -> bool:
        """Validate a generated example meets quality criteria."""
        if not self.config.quality_filter:
            return True
        instruction = example.get("instruction", "")
        output = example.get("output", "")
        if len(instruction) < self.config.min_instruction_length:
            return False
        if len(output) < self.config.min_response_length:
            return False
        return True

    def _deduplicate(self, examples: List[Dict[str, str]]) -> List[Dict[str, str]]:
        """Remove near-duplicate generated examples."""
        seen = set()
        unique = []
        for ex in examples:
            key = ex["instruction"].lower().strip()[:100]
            if key not in seen:
                seen.add(key)
                unique.append(ex)
        removed = len(examples) - len(unique)
        if removed > 0:
            logger.info("dedup_removed", count=removed)
        return unique


class EvolInstructGenerator:
    """Evol-Instruct: evolve instructions through increasing complexity.

    Based on Xu et al. (2023) - WizardLM Evol-Instruct.
    """

    EVOLUTION_TYPES = [
        "add_constraints",
        "deepen",
        "concretize",
        "increase_reasoning",
        "complicate_input",
    ]

    EVOLUTION_PROMPTS = {
        "add_constraints": (
            "Rewrite the following instruction by adding more constraints or requirements:\n\n"
            "Original: {instruction}\n\n"
            "Evolved instruction (more constrained):"
        ),
        "deepen": (
            "Rewrite the following instruction to require deeper understanding or more steps:\n\n"
            "Original: {instruction}\n\n"
            "Evolved instruction (deeper):"
        ),
        "concretize": (
            "Rewrite the following instruction to be more specific and concrete:\n\n"
            "Original: {instruction}\n\n"
            "Evolved instruction (more specific):"
        ),
        "increase_reasoning": (
            "Rewrite the following instruction to require more complex reasoning:\n\n"
            "Original: {instruction}\n\n"
            "Evolved instruction (more reasoning):"
        ),
        "complicate_input": (
            "Rewrite the following instruction to involve more complex or nested input:\n\n"
            "Original: {instruction}\n\n"
            "Evolved instruction (more complex input):"
        ),
    }

    RESPONSE_PROMPT = (
        "Provide a detailed, high-quality response to the following instruction:\n\n"
        "Instruction: {instruction}\n\n"
        "Response:"
    )

    def __init__(self, config: GenerationConfig, client: Optional[LLMClient] = None):
        self.config = config
        self.client = client or LLMClient(config.model_name)

    def generate(
        self,
        seed_instructions: List[str],
        num_evolutions: int = 3,
        evolutions_per_instruction: int = 1,
    ) -> Dataset:
        """Evolve seed instructions through complexity levels.

        Args:
            seed_instructions: Starting instructions to evolve.
            num_evolutions: Number of evolution steps per instruction.
            evolutions_per_instruction: Number of evolved variants per instruction.

        Returns:
            Dataset with evolved instruction-response pairs.
        """
        logger.info(
            "evol_instruct_start",
            num_seeds=len(seed_instructions),
            num_evolutions=num_evolutions,
        )

        random.seed(self.config.seed)
        all_pairs = []

        for instruction in seed_instructions:
            for _ in range(evolutions_per_instruction):
                evolved = instruction
                for step in range(num_evolutions):
                    evo_type = random.choice(self.EVOLUTION_TYPES)
                    prompt = self.EVOLUTION_PROMPTS[evo_type].format(
                        instruction=evolved
                    )

                    try:
                        evolved = self.client.generate(
                            prompt,
                            temperature=self.config.temperature,
                            max_tokens=512,
                        ).strip()
                    except Exception as e:
                        logger.warning("evolution_error", step=step, error=str(e))
                        break

                # Generate response for the evolved instruction
                try:
                    response_prompt = self.RESPONSE_PROMPT.format(instruction=evolved)
                    response = self.client.generate(
                        response_prompt,
                        temperature=self.config.temperature,
                        max_tokens=self.config.max_tokens,
                    ).strip()

                    all_pairs.append({
                        "instruction": evolved,
                        "input": "",
                        "output": response,
                        "evolution_depth": num_evolutions,
                    })
                except Exception as e:
                    logger.warning("response_generation_error", error=str(e))

        logger.info("evol_instruct_complete", total=len(all_pairs))
        return Dataset.from_list(all_pairs)


class BacktranslationGenerator:
    """Backtranslation: generate instructions from existing responses.

    Given high-quality responses, generate corresponding instructions.
    """

    BACKTRANSLATION_PROMPT = (
        "Given the following high-quality response, generate a clear and specific "
        "instruction that would naturally lead to this response:\n\n"
        "Response:\n{response}\n\n"
        "Generate only the instruction, nothing else:\n"
        "Instruction:"
    )

    def __init__(self, config: GenerationConfig, client: Optional[LLMClient] = None):
        self.config = config
        self.client = client or LLMClient(config.model_name)

    def generate(
        self,
        responses: List[str],
        categories: Optional[List[str]] = None,
    ) -> Dataset:
        """Generate instructions from existing responses via backtranslation.

        Args:
            responses: List of high-quality responses.
            categories: Optional category labels for each response.

        Returns:
            Dataset with backtranslated instruction-response pairs.
        """
        logger.info("backtranslation_start", num_responses=len(responses))

        pairs = []
        for i, response in enumerate(responses):
            prompt = self.BACKTRANSLATION_PROMPT.format(response=response)

            try:
                instruction = self.client.generate(
                    prompt,
                    temperature=self.config.temperature,
                    max_tokens=256,
                ).strip()

                pair = {
                    "instruction": instruction,
                    "input": "",
                    "output": response,
                }
                if categories and i < len(categories):
                    pair["category"] = categories[i]

                pairs.append(pair)
            except Exception as e:
                logger.warning("backtranslation_error", index=i, error=str(e))

        logger.info("backtranslation_complete", total=len(pairs))
        return Dataset.from_list(pairs)


def save_generated_dataset(
    dataset: Dataset,
    output_path: str,
    format: str = "jsonl",
) -> None:
    """Save generated dataset to disk.

    Args:
        dataset: Generated dataset.
        output_path: Output file path.
        format: Output format (jsonl, json, parquet).
    """
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if format == "jsonl":
        with open(path, "w") as f:
            for example in dataset:
                f.write(json.dumps(example) + "\n")
    elif format == "json":
        with open(path, "w") as f:
            json.dump(list(dataset), f, indent=2)
    elif format == "parquet":
        dataset.to_parquet(str(path))
    else:
        raise ValueError(f"Unsupported format: {format}")

    logger.info("dataset_saved", path=str(path), format=format, size=len(dataset))
