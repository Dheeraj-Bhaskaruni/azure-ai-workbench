"""Text generation with configurable sampling parameters and streaming support.

Production-ready text generation with support for various decoding strategies,
repetition penalties, and token-level streaming.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Generator, List, Optional, Union

import torch

from src.config.logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class SamplingParams:
    """Text generation sampling parameters."""

    max_new_tokens: int = 256
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = 50
    do_sample: bool = True
    num_beams: int = 1
    repetition_penalty: float = 1.1
    length_penalty: float = 1.0
    no_repeat_ngram_size: int = 0
    early_stopping: bool = False
    num_return_sequences: int = 1
    stop_strings: List[str] = field(default_factory=list)

    def to_generate_kwargs(self) -> Dict[str, Any]:
        """Convert to HuggingFace generate() kwargs."""
        kwargs = {
            "max_new_tokens": self.max_new_tokens,
            "temperature": self.temperature if self.do_sample else 1.0,
            "top_p": self.top_p if self.do_sample else 1.0,
            "top_k": self.top_k if self.do_sample else 0,
            "do_sample": self.do_sample,
            "num_beams": self.num_beams,
            "repetition_penalty": self.repetition_penalty,
            "length_penalty": self.length_penalty,
            "no_repeat_ngram_size": self.no_repeat_ngram_size,
            "early_stopping": self.early_stopping,
            "num_return_sequences": self.num_return_sequences,
        }
        return kwargs


@dataclass
class GenerationResult:
    """Result of text generation."""

    text: str
    prompt: str
    num_tokens_generated: int = 0
    num_tokens_prompt: int = 0
    generation_time_seconds: float = 0.0
    tokens_per_second: float = 0.0
    finish_reason: str = "stop"


class TextGenerator:
    """High-level text generator with sampling parameters and streaming."""

    def __init__(
        self,
        model=None,
        tokenizer=None,
        default_params: Optional[SamplingParams] = None,
        device: str = "auto",
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.default_params = default_params or SamplingParams()

        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

    def generate(
        self,
        prompt: str,
        params: Optional[SamplingParams] = None,
        system_prompt: Optional[str] = None,
    ) -> GenerationResult:
        """Generate text from a prompt.

        Args:
            prompt: Input prompt text.
            params: Sampling parameters (uses defaults if None).
            system_prompt: Optional system prompt to prepend.

        Returns:
            GenerationResult with generated text and metadata.
        """
        import time

        params = params or self.default_params

        if system_prompt:
            full_prompt = f"{system_prompt}\n\n{prompt}"
        else:
            full_prompt = prompt

        inputs = self.tokenizer(
            full_prompt,
            return_tensors="pt",
            truncation=True,
            max_length=4096 - params.max_new_tokens,
        ).to(self.device)

        prompt_length = inputs.input_ids.shape[1]

        self.model.eval()
        start_time = time.time()

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                **params.to_generate_kwargs(),
                pad_token_id=self.tokenizer.pad_token_id,
            )

        generation_time = time.time() - start_time

        # Decode only the generated portion
        generated_ids = outputs[0][prompt_length:]
        generated_text = self.tokenizer.decode(
            generated_ids, skip_special_tokens=True
        )

        # Apply stop strings
        for stop in params.stop_strings:
            if stop in generated_text:
                generated_text = generated_text[: generated_text.index(stop)]

        num_generated = len(generated_ids)
        tokens_per_sec = num_generated / generation_time if generation_time > 0 else 0

        return GenerationResult(
            text=generated_text.strip(),
            prompt=prompt,
            num_tokens_generated=num_generated,
            num_tokens_prompt=prompt_length,
            generation_time_seconds=round(generation_time, 4),
            tokens_per_second=round(tokens_per_sec, 2),
        )

    def generate_stream(
        self,
        prompt: str,
        params: Optional[SamplingParams] = None,
        callback: Optional[Callable[[str], None]] = None,
    ) -> Generator[str, None, None]:
        """Generate text with token-level streaming.

        Args:
            prompt: Input prompt.
            params: Sampling parameters.
            callback: Optional callback for each token.

        Yields:
            Generated tokens one at a time.
        """
        from transformers import TextIteratorStreamer
        from threading import Thread

        params = params or self.default_params

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
        ).to(self.device)

        streamer = TextIteratorStreamer(
            self.tokenizer,
            skip_prompt=True,
            skip_special_tokens=True,
        )

        generation_kwargs = {
            **inputs,
            **params.to_generate_kwargs(),
            "streamer": streamer,
            "pad_token_id": self.tokenizer.pad_token_id,
        }

        thread = Thread(target=self.model.generate, kwargs=generation_kwargs)
        thread.start()

        generated_text = ""
        for token in streamer:
            generated_text += token

            # Check stop strings
            should_stop = False
            for stop in params.stop_strings:
                if stop in generated_text:
                    token = token[: token.index(stop)] if stop in token else ""
                    should_stop = True

            if token:
                if callback:
                    callback(token)
                yield token

            if should_stop:
                break

        thread.join()

    def generate_batch(
        self,
        prompts: List[str],
        params: Optional[SamplingParams] = None,
    ) -> List[GenerationResult]:
        """Generate text for multiple prompts.

        Args:
            prompts: List of input prompts.
            params: Sampling parameters.

        Returns:
            List of GenerationResults.
        """
        import time

        params = params or self.default_params
        results = []

        # Tokenize all prompts
        self.tokenizer.padding_side = "left"
        inputs = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=4096 - params.max_new_tokens,
        ).to(self.device)

        self.model.eval()
        start_time = time.time()

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                **params.to_generate_kwargs(),
                pad_token_id=self.tokenizer.pad_token_id,
            )

        total_time = time.time() - start_time

        for i, (prompt, output) in enumerate(zip(prompts, outputs)):
            prompt_len = (inputs.input_ids[i] != self.tokenizer.pad_token_id).sum()
            generated_ids = output[prompt_len:]
            generated_text = self.tokenizer.decode(
                generated_ids, skip_special_tokens=True
            )

            for stop in params.stop_strings:
                if stop in generated_text:
                    generated_text = generated_text[: generated_text.index(stop)]

            results.append(
                GenerationResult(
                    text=generated_text.strip(),
                    prompt=prompt,
                    num_tokens_generated=len(generated_ids),
                    num_tokens_prompt=int(prompt_len),
                    generation_time_seconds=round(total_time / len(prompts), 4),
                )
            )

        self.tokenizer.padding_side = "right"
        return results

    def chat(
        self,
        messages: List[Dict[str, str]],
        params: Optional[SamplingParams] = None,
    ) -> GenerationResult:
        """Generate a response in a chat format.

        Args:
            messages: List of message dicts with 'role' and 'content'.
            params: Sampling parameters.

        Returns:
            GenerationResult.
        """
        if hasattr(self.tokenizer, "apply_chat_template"):
            prompt = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        else:
            # Fallback: simple formatting
            prompt = "\n".join(
                f"{msg['role']}: {msg['content']}" for msg in messages
            )
            prompt += "\nassistant:"

        return self.generate(prompt, params)
