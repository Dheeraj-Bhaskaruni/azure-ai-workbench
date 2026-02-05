"""Tokenizer management and token counting service."""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import Optional

from transformers import AutoTokenizer, PreTrainedTokenizerBase

logger = logging.getLogger(__name__)


class TokenizerService:
    """Centralized tokenizer management with caching and token counting."""

    def __init__(
        self,
        model_name_or_path: str,
        trust_remote_code: bool = False,
        padding_side: str = "left",
    ) -> None:
        self.model_name_or_path = model_name_or_path
        self._tokenizer = AutoTokenizer.from_pretrained(
            model_name_or_path,
            trust_remote_code=trust_remote_code,
            padding_side=padding_side,
        )
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token

        logger.info(
            "TokenizerService initialized: model=%s, vocab_size=%d",
            model_name_or_path,
            self._tokenizer.vocab_size,
        )

    @property
    def tokenizer(self) -> PreTrainedTokenizerBase:
        """Return the underlying tokenizer instance."""
        return self._tokenizer

    @property
    def vocab_size(self) -> int:
        """Return the vocabulary size."""
        return self._tokenizer.vocab_size

    @property
    def eos_token_id(self) -> Optional[int]:
        """Return the end-of-sequence token ID."""
        return self._tokenizer.eos_token_id

    @property
    def pad_token_id(self) -> Optional[int]:
        """Return the padding token ID."""
        return self._tokenizer.pad_token_id

    def count_tokens(self, text: str) -> int:
        """Count the number of tokens in a text string.

        Args:
            text: Input text to tokenize.

        Returns:
            Number of tokens.
        """
        return len(self._tokenizer.encode(text, add_special_tokens=False))

    def count_messages_tokens(self, messages: list[dict[str, str]]) -> int:
        """Count tokens in a list of chat messages.

        Uses the chat template if available, otherwise concatenates messages.

        Args:
            messages: List of message dicts with 'role' and 'content' keys.

        Returns:
            Total token count.
        """
        try:
            formatted = self._tokenizer.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True
            )
            return len(formatted)
        except Exception:
            total = 0
            for msg in messages:
                role_tokens = self.count_tokens(msg.get("role", ""))
                content_tokens = self.count_tokens(msg.get("content", ""))
                total += role_tokens + content_tokens + 4  # overhead per message
            total += 2  # priming tokens
            return total

    def encode(
        self,
        text: str,
        max_length: Optional[int] = None,
        truncation: bool = True,
        padding: bool = False,
    ) -> list[int]:
        """Encode text to token IDs.

        Args:
            text: Input text.
            max_length: Maximum sequence length.
            truncation: Whether to truncate.
            padding: Whether to pad.

        Returns:
            List of token IDs.
        """
        kwargs: dict = {"truncation": truncation}
        if max_length is not None:
            kwargs["max_length"] = max_length
        if padding:
            kwargs["padding"] = "max_length" if max_length else True

        return self._tokenizer.encode(text, **kwargs)

    def decode(
        self,
        token_ids: list[int],
        skip_special_tokens: bool = True,
    ) -> str:
        """Decode token IDs back to text.

        Args:
            token_ids: List of token IDs.
            skip_special_tokens: Whether to skip special tokens.

        Returns:
            Decoded text string.
        """
        return self._tokenizer.decode(token_ids, skip_special_tokens=skip_special_tokens)

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        add_generation_prompt: bool = True,
    ) -> str:
        """Apply the model's chat template to format messages.

        Args:
            messages: List of message dicts.
            add_generation_prompt: Whether to add the generation prompt.

        Returns:
            Formatted prompt string.
        """
        return self._tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )

    def truncate_to_max_tokens(
        self, text: str, max_tokens: int
    ) -> str:
        """Truncate text to a maximum number of tokens.

        Args:
            text: Input text.
            max_tokens: Maximum number of tokens.

        Returns:
            Truncated text.
        """
        tokens = self._tokenizer.encode(text, add_special_tokens=False)
        if len(tokens) <= max_tokens:
            return text
        truncated_tokens = tokens[:max_tokens]
        return self._tokenizer.decode(truncated_tokens, skip_special_tokens=True)


@lru_cache(maxsize=8)
def get_tokenizer_service(model_name_or_path: str) -> TokenizerService:
    """Get or create a cached TokenizerService instance.

    Args:
        model_name_or_path: Model identifier.

    Returns:
        Cached TokenizerService instance.
    """
    return TokenizerService(model_name_or_path)
