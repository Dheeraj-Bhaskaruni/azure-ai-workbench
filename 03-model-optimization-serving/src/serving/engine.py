"""Inference engine abstraction with PyTorch, ONNX, and vLLM backends."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, AsyncIterator, Optional

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedTokenizerBase,
    TextIteratorStreamer,
)

logger = logging.getLogger(__name__)


class InferenceEngine(ABC):
    """Abstract base class for inference engines."""

    @abstractmethod
    async def generate(
        self,
        prompt: str,
        max_new_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 1.0,
        top_k: int = 50,
        stop: Optional[list[str]] = None,
        **kwargs: Any,
    ) -> str:
        """Generate text for a given prompt.

        Args:
            prompt: Input prompt text.
            max_new_tokens: Maximum tokens to generate.
            temperature: Sampling temperature.
            top_p: Nucleus sampling probability.
            top_k: Top-k sampling.
            stop: Stop sequences.
            **kwargs: Backend-specific arguments.

        Returns:
            Generated text string.
        """
        ...

    @abstractmethod
    async def generate_stream(
        self,
        prompt: str,
        max_new_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 1.0,
        top_k: int = 50,
        stop: Optional[list[str]] = None,
        **kwargs: Any,
    ) -> AsyncIterator[str]:
        """Stream generated tokens one at a time.

        Args:
            prompt: Input prompt text.
            max_new_tokens: Maximum tokens to generate.
            temperature: Sampling temperature.
            top_p: Nucleus sampling probability.
            top_k: Top-k sampling.
            stop: Stop sequences.
            **kwargs: Backend-specific arguments.

        Yields:
            Individual token strings.
        """
        ...

    @abstractmethod
    def get_tokenizer(self) -> PreTrainedTokenizerBase:
        """Return the tokenizer used by this engine."""
        ...

    @abstractmethod
    def get_model_name(self) -> str:
        """Return the model name/identifier."""
        ...

    @abstractmethod
    async def health_check(self) -> bool:
        """Check if the engine is healthy and ready for inference."""
        ...


class PyTorchEngine(InferenceEngine):
    """Inference engine using native PyTorch / HuggingFace transformers."""

    def __init__(
        self,
        model_name_or_path: str,
        torch_dtype: str = "float16",
        device_map: str = "auto",
        trust_remote_code: bool = False,
        max_model_len: int = 4096,
    ) -> None:
        self.model_name_or_path = model_name_or_path
        self.max_model_len = max_model_len

        dtype_map = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }
        dtype = dtype_map.get(torch_dtype, torch.float16)

        logger.info("Loading PyTorch model: %s", model_name_or_path)
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name_or_path, trust_remote_code=trust_remote_code
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            torch_dtype=dtype,
            device_map=device_map,
            trust_remote_code=trust_remote_code,
        )
        self.model.eval()
        self.device = next(self.model.parameters()).device
        logger.info("PyTorch model loaded on device: %s", self.device)

    async def generate(
        self,
        prompt: str,
        max_new_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 1.0,
        top_k: int = 50,
        stop: Optional[list[str]] = None,
        **kwargs: Any,
    ) -> str:
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_model_len,
        ).to(self.device)

        gen_kwargs = _build_generation_kwargs(
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            eos_token_id=self.tokenizer.eos_token_id,
            pad_token_id=self.tokenizer.pad_token_id,
            **kwargs,
        )

        with torch.no_grad():
            outputs = self.model.generate(**inputs, **gen_kwargs)

        generated_ids = outputs[0][inputs["input_ids"].shape[1]:]
        text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)

        if stop:
            text = _apply_stop_sequences(text, stop)

        return text

    async def generate_stream(
        self,
        prompt: str,
        max_new_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 1.0,
        top_k: int = 50,
        stop: Optional[list[str]] = None,
        **kwargs: Any,
    ) -> AsyncIterator[str]:
        import asyncio
        from threading import Thread

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_model_len,
        ).to(self.device)

        streamer = TextIteratorStreamer(
            self.tokenizer, skip_prompt=True, skip_special_tokens=True
        )

        gen_kwargs = _build_generation_kwargs(
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            eos_token_id=self.tokenizer.eos_token_id,
            pad_token_id=self.tokenizer.pad_token_id,
            streamer=streamer,
            **kwargs,
        )

        thread = Thread(
            target=lambda: self.model.generate(**inputs, **gen_kwargs),
            daemon=True,
        )
        thread.start()

        accumulated = ""
        for token_text in streamer:
            accumulated += token_text
            if stop and any(s in accumulated for s in stop):
                for s in stop:
                    if s in accumulated:
                        accumulated = accumulated[: accumulated.index(s)]
                yield accumulated
                return
            yield token_text
            await asyncio.sleep(0)

    def get_tokenizer(self) -> PreTrainedTokenizerBase:
        return self.tokenizer

    def get_model_name(self) -> str:
        return self.model_name_or_path

    async def health_check(self) -> bool:
        try:
            test_input = self.tokenizer("test", return_tensors="pt").to(self.device)
            with torch.no_grad():
                self.model(**test_input)
            return True
        except Exception:
            return False


class ONNXEngine(InferenceEngine):
    """Inference engine using ONNX Runtime."""

    def __init__(
        self,
        model_path: str,
        tokenizer_path: Optional[str] = None,
        device: str = "cpu",
        max_model_len: int = 4096,
    ) -> None:
        import onnxruntime as ort

        self.model_path = model_path
        self.max_model_len = max_model_len

        tokenizer_dir = tokenizer_path or str(Path(model_path).parent)
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, trust_remote_code=False)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        providers = ["CPUExecutionProvider"]
        if device == "cuda":
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]

        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.session = ort.InferenceSession(
            model_path, sess_options=sess_options, providers=providers
        )
        logger.info("ONNX model loaded: %s (providers=%s)", model_path, providers)

    async def generate(
        self,
        prompt: str,
        max_new_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 1.0,
        top_k: int = 50,
        stop: Optional[list[str]] = None,
        **kwargs: Any,
    ) -> str:
        import numpy as np

        encoded = self.tokenizer(
            prompt,
            return_tensors="np",
            truncation=True,
            max_length=self.max_model_len,
        )

        input_ids = encoded["input_ids"]
        attention_mask = encoded["attention_mask"]

        generated_tokens: list[int] = []

        for _ in range(max_new_tokens):
            ort_inputs = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
            }
            outputs = self.session.run(None, ort_inputs)
            logits = outputs[0][:, -1, :]

            if temperature > 0:
                logits = logits / temperature

            probs = _softmax(logits)
            next_token = int(np.argmax(probs, axis=-1)[0])

            if next_token == self.tokenizer.eos_token_id:
                break

            generated_tokens.append(next_token)
            input_ids = np.concatenate(
                [input_ids, np.array([[next_token]])], axis=1
            )
            attention_mask = np.concatenate(
                [attention_mask, np.array([[1]])], axis=1
            )

        text = self.tokenizer.decode(generated_tokens, skip_special_tokens=True)
        if stop:
            text = _apply_stop_sequences(text, stop)
        return text

    async def generate_stream(
        self,
        prompt: str,
        max_new_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 1.0,
        top_k: int = 50,
        stop: Optional[list[str]] = None,
        **kwargs: Any,
    ) -> AsyncIterator[str]:
        import asyncio
        import numpy as np

        encoded = self.tokenizer(
            prompt,
            return_tensors="np",
            truncation=True,
            max_length=self.max_model_len,
        )

        input_ids = encoded["input_ids"]
        attention_mask = encoded["attention_mask"]
        accumulated = ""

        for _ in range(max_new_tokens):
            ort_inputs = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
            }
            outputs = self.session.run(None, ort_inputs)
            logits = outputs[0][:, -1, :]

            if temperature > 0:
                logits = logits / temperature

            probs = _softmax(logits)
            next_token = int(np.argmax(probs, axis=-1)[0])

            if next_token == self.tokenizer.eos_token_id:
                break

            token_text = self.tokenizer.decode([next_token], skip_special_tokens=True)
            accumulated += token_text

            if stop and any(s in accumulated for s in stop):
                break

            yield token_text
            input_ids = np.concatenate(
                [input_ids, np.array([[next_token]])], axis=1
            )
            attention_mask = np.concatenate(
                [attention_mask, np.array([[1]])], axis=1
            )
            await asyncio.sleep(0)

    def get_tokenizer(self) -> PreTrainedTokenizerBase:
        return self.tokenizer

    def get_model_name(self) -> str:
        return self.model_path

    async def health_check(self) -> bool:
        try:
            import numpy as np
            dummy = {
                "input_ids": np.array([[1, 2, 3]], dtype=np.int64),
                "attention_mask": np.array([[1, 1, 1]], dtype=np.int64),
            }
            self.session.run(None, dummy)
            return True
        except Exception:
            return False


class VLLMEngine(InferenceEngine):
    """Inference engine using vLLM for high-throughput serving."""

    def __init__(
        self,
        model_name_or_path: str,
        tensor_parallel_size: int = 1,
        gpu_memory_utilization: float = 0.90,
        max_model_len: int = 4096,
        trust_remote_code: bool = False,
        dtype: str = "float16",
    ) -> None:
        from vllm import LLM, SamplingParams

        self.model_name_or_path = model_name_or_path
        self._SamplingParams = SamplingParams

        logger.info("Loading vLLM model: %s", model_name_or_path)
        self.llm = LLM(
            model=model_name_or_path,
            tensor_parallel_size=tensor_parallel_size,
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=max_model_len,
            trust_remote_code=trust_remote_code,
            dtype=dtype,
        )
        self.tokenizer = self.llm.get_tokenizer()
        logger.info("vLLM model loaded: %s", model_name_or_path)

    async def generate(
        self,
        prompt: str,
        max_new_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 1.0,
        top_k: int = 50,
        stop: Optional[list[str]] = None,
        **kwargs: Any,
    ) -> str:
        sampling_params = self._SamplingParams(
            max_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            stop=stop,
        )

        outputs = self.llm.generate([prompt], sampling_params)
        return outputs[0].outputs[0].text

    async def generate_stream(
        self,
        prompt: str,
        max_new_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 1.0,
        top_k: int = 50,
        stop: Optional[list[str]] = None,
        **kwargs: Any,
    ) -> AsyncIterator[str]:
        # vLLM streaming requires the async engine; fall back to chunked output
        text = await self.generate(
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            stop=stop,
        )
        chunk_size = 4
        for i in range(0, len(text), chunk_size):
            yield text[i : i + chunk_size]

    def get_tokenizer(self) -> PreTrainedTokenizerBase:
        return self.tokenizer

    def get_model_name(self) -> str:
        return self.model_name_or_path

    async def health_check(self) -> bool:
        try:
            sampling_params = self._SamplingParams(max_tokens=1, temperature=0)
            outputs = self.llm.generate(["test"], sampling_params)
            return len(outputs) > 0
        except Exception:
            return False


def create_engine(
    backend: str,
    model_name_or_path: str,
    **kwargs: Any,
) -> InferenceEngine:
    """Factory function to create the appropriate inference engine.

    Args:
        backend: One of 'pytorch', 'onnx', 'vllm'.
        model_name_or_path: Model path or HuggingFace model name.
        **kwargs: Backend-specific keyword arguments.

    Returns:
        An initialized InferenceEngine instance.
    """
    engines = {
        "pytorch": PyTorchEngine,
        "onnx": ONNXEngine,
        "vllm": VLLMEngine,
    }

    engine_cls = engines.get(backend)
    if engine_cls is None:
        raise ValueError(f"Unknown backend: {backend}. Choose from {list(engines.keys())}")

    return engine_cls(model_name_or_path=model_name_or_path, **kwargs)


def _build_generation_kwargs(
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
    eos_token_id: int,
    pad_token_id: int,
    **extra: Any,
) -> dict[str, Any]:
    """Build generation kwargs for HuggingFace generate()."""
    kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "eos_token_id": eos_token_id,
        "pad_token_id": pad_token_id,
    }

    if temperature > 0:
        kwargs["do_sample"] = True
        kwargs["temperature"] = temperature
        kwargs["top_p"] = top_p
        kwargs["top_k"] = top_k
    else:
        kwargs["do_sample"] = False

    kwargs.update(extra)
    return kwargs


def _apply_stop_sequences(text: str, stop: list[str]) -> str:
    """Truncate text at the first occurrence of any stop sequence."""
    earliest = len(text)
    for seq in stop:
        idx = text.find(seq)
        if idx != -1 and idx < earliest:
            earliest = idx
    return text[:earliest]


def _softmax(x: Any) -> Any:
    """Compute softmax for numpy array."""
    import numpy as np
    e_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return e_x / e_x.sum(axis=-1, keepdims=True)
