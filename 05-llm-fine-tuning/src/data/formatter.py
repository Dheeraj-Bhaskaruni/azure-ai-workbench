"""Dataset formatters for converting raw data into model-specific prompt templates.

Supports Alpaca, ChatML, Llama, and DPO formats with configurable
system prompts and special tokens.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

from datasets import Dataset

from src.config.logging_config import get_logger

logger = get_logger(__name__)


class BaseFormatter(ABC):
    """Base class for all dataset formatters."""

    def __init__(
        self,
        system_prompt: Optional[str] = None,
        instruction_column: str = "instruction",
        input_column: str = "input",
        output_column: str = "output",
    ):
        self.system_prompt = system_prompt
        self.instruction_column = instruction_column
        self.input_column = input_column
        self.output_column = output_column

    @abstractmethod
    def format_example(self, example: Dict[str, Any]) -> Dict[str, str]:
        """Format a single example into the target template."""
        ...

    def format_dataset(
        self,
        dataset: Dataset,
        num_proc: int = 4,
    ) -> Dataset:
        """Apply formatting to an entire dataset.

        Args:
            dataset: Input dataset.
            num_proc: Number of parallel workers.

        Returns:
            Formatted dataset with a 'text' column.
        """
        formatted = dataset.map(
            self.format_example,
            num_proc=num_proc,
            desc=f"Formatting with {self.__class__.__name__}",
        )
        logger.info(
            "dataset_formatted",
            formatter=self.__class__.__name__,
            num_examples=len(formatted),
        )
        return formatted


class AlpacaFormatter(BaseFormatter):
    """Alpaca-style instruction formatting.

    Template:
        Below is an instruction that describes a task...
        ### Instruction:
        {instruction}
        ### Input:
        {input}
        ### Response:
        {response}
    """

    TEMPLATE_WITH_INPUT = (
        "Below is an instruction that describes a task, paired with further context. "
        "Write a response that appropriately completes the request.\n\n"
        "### Instruction:\n{instruction}\n\n"
        "### Input:\n{input}\n\n"
        "### Response:\n{output}"
    )

    TEMPLATE_NO_INPUT = (
        "Below is an instruction that describes a task. "
        "Write a response that appropriately completes the request.\n\n"
        "### Instruction:\n{instruction}\n\n"
        "### Response:\n{output}"
    )

    def format_example(self, example: Dict[str, Any]) -> Dict[str, str]:
        instruction = example.get(self.instruction_column, "")
        input_text = example.get(self.input_column, "")
        output = example.get(self.output_column, "")

        if input_text and input_text.strip():
            text = self.TEMPLATE_WITH_INPUT.format(
                instruction=instruction,
                input=input_text,
                output=output,
            )
        else:
            text = self.TEMPLATE_NO_INPUT.format(
                instruction=instruction,
                output=output,
            )

        return {"text": text}


class ChatMLFormatter(BaseFormatter):
    """ChatML format used by OpenAI-compatible models.

    Template:
        <|im_start|>system
        {system_prompt}<|im_end|>
        <|im_start|>user
        {instruction}<|im_end|>
        <|im_start|>assistant
        {response}<|im_end|>
    """

    DEFAULT_SYSTEM_PROMPT = "You are a helpful AI assistant."

    def format_example(self, example: Dict[str, Any]) -> Dict[str, str]:
        system = self.system_prompt or self.DEFAULT_SYSTEM_PROMPT
        instruction = example.get(self.instruction_column, "")
        input_text = example.get(self.input_column, "")
        output = example.get(self.output_column, "")

        user_content = instruction
        if input_text and input_text.strip():
            user_content = f"{instruction}\n\n{input_text}"

        text = (
            f"<|im_start|>system\n{system}<|im_end|>\n"
            f"<|im_start|>user\n{user_content}<|im_end|>\n"
            f"<|im_start|>assistant\n{output}<|im_end|>"
        )

        return {"text": text}

    def format_multiturn(
        self,
        messages: List[Dict[str, str]],
        system_prompt: Optional[str] = None,
    ) -> str:
        """Format a multi-turn conversation into ChatML.

        Args:
            messages: List of dicts with 'role' and 'content'.
            system_prompt: Optional system prompt override.

        Returns:
            ChatML formatted string.
        """
        system = system_prompt or self.system_prompt or self.DEFAULT_SYSTEM_PROMPT
        parts = [f"<|im_start|>system\n{system}<|im_end|>"]

        for msg in messages:
            role = msg["role"]
            content = msg["content"]
            parts.append(f"<|im_start|>{role}\n{content}<|im_end|>")

        return "\n".join(parts)


class LlamaFormatter(BaseFormatter):
    """Llama 2/3 chat format.

    Template:
        <s>[INST] <<SYS>>
        {system_prompt}
        <</SYS>>
        {instruction} [/INST] {response} </s>
    """

    DEFAULT_SYSTEM_PROMPT = (
        "You are a helpful, respectful and honest assistant. "
        "Always answer as helpfully as possible, while being safe."
    )

    def format_example(self, example: Dict[str, Any]) -> Dict[str, str]:
        system = self.system_prompt or self.DEFAULT_SYSTEM_PROMPT
        instruction = example.get(self.instruction_column, "")
        input_text = example.get(self.input_column, "")
        output = example.get(self.output_column, "")

        user_content = instruction
        if input_text and input_text.strip():
            user_content = f"{instruction}\n\n{input_text}"

        text = (
            f"<s>[INST] <<SYS>>\n{system}\n<</SYS>>\n\n"
            f"{user_content} [/INST] {output} </s>"
        )

        return {"text": text}

    def format_multiturn(
        self,
        turns: List[Dict[str, str]],
        system_prompt: Optional[str] = None,
    ) -> str:
        """Format multi-turn conversation for Llama.

        Args:
            turns: List of dicts with 'user' and 'assistant' keys.
            system_prompt: Optional system prompt override.

        Returns:
            Llama-formatted string.
        """
        system = system_prompt or self.system_prompt or self.DEFAULT_SYSTEM_PROMPT
        parts = []

        for i, turn in enumerate(turns):
            user_msg = turn["user"]
            assistant_msg = turn["assistant"]

            if i == 0:
                parts.append(
                    f"<s>[INST] <<SYS>>\n{system}\n<</SYS>>\n\n"
                    f"{user_msg} [/INST] {assistant_msg} </s>"
                )
            else:
                parts.append(
                    f"<s>[INST] {user_msg} [/INST] {assistant_msg} </s>"
                )

        return "".join(parts)


class DPOFormatter(BaseFormatter):
    """Formatter for DPO (Direct Preference Optimization) training data.

    Expects data with prompt, chosen, and rejected columns.
    """

    def __init__(
        self,
        prompt_column: str = "prompt",
        chosen_column: str = "chosen",
        rejected_column: str = "rejected",
        system_prompt: Optional[str] = None,
        inner_formatter: Optional[BaseFormatter] = None,
        **kwargs,
    ):
        super().__init__(system_prompt=system_prompt, **kwargs)
        self.prompt_column = prompt_column
        self.chosen_column = chosen_column
        self.rejected_column = rejected_column
        self.inner_formatter = inner_formatter

    def format_example(self, example: Dict[str, Any]) -> Dict[str, str]:
        prompt = example.get(self.prompt_column, "")
        chosen = example.get(self.chosen_column, "")
        rejected = example.get(self.rejected_column, "")

        # Handle nested conversation format (e.g., Anthropic HH-RLHF)
        if isinstance(chosen, list):
            chosen = self._flatten_messages(chosen)
        if isinstance(rejected, list):
            rejected = self._flatten_messages(rejected)

        result = {
            "prompt": prompt,
            "chosen": chosen,
            "rejected": rejected,
        }

        return result

    @staticmethod
    def _flatten_messages(messages: List[Dict[str, str]]) -> str:
        """Flatten a list of message dicts into a single string."""
        parts = []
        for msg in messages:
            role = msg.get("role", "")
            content = msg.get("content", "")
            parts.append(f"{role}: {content}")
        return "\n".join(parts)


def get_formatter(
    format_name: str,
    system_prompt: Optional[str] = None,
    **kwargs,
) -> BaseFormatter:
    """Factory function to get the appropriate formatter.

    Args:
        format_name: Format name (alpaca, chatml, llama, dpo).
        system_prompt: Optional system prompt.
        **kwargs: Additional formatter-specific arguments.

    Returns:
        Configured formatter instance.
    """
    formatters = {
        "alpaca": AlpacaFormatter,
        "chatml": ChatMLFormatter,
        "llama": LlamaFormatter,
        "dpo": DPOFormatter,
    }

    if format_name not in formatters:
        raise ValueError(
            f"Unknown format: {format_name}. Available: {list(formatters.keys())}"
        )

    return formatters[format_name](system_prompt=system_prompt, **kwargs)
