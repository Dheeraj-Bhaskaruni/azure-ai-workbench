"""Validate ONNX model outputs against PyTorch reference outputs."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
import onnxruntime as ort
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

logger = logging.getLogger(__name__)


@dataclass
class ValidationResult:
    """Result of ONNX vs PyTorch output comparison."""

    is_valid: bool
    max_absolute_error: float
    mean_absolute_error: float
    max_relative_error: float
    cosine_similarity: float
    num_mismatched_elements: int
    total_elements: int
    atol_used: float
    rtol_used: float
    details: dict[str, Any]

    @property
    def mismatch_rate(self) -> float:
        """Fraction of elements that exceed tolerance."""
        if self.total_elements == 0:
            return 0.0
        return self.num_mismatched_elements / self.total_elements


class ONNXValidator:
    """Validate ONNX model outputs against the original PyTorch model.

    Compares logits and ensures numerical consistency within
    configurable tolerance.
    """

    def __init__(
        self,
        pytorch_model_path: str,
        onnx_model_path: Path,
        atol: float = 1e-3,
        rtol: float = 1e-3,
        device: str = "cpu",
    ) -> None:
        self.pytorch_model_path = pytorch_model_path
        self.onnx_model_path = Path(onnx_model_path)
        self.atol = atol
        self.rtol = rtol
        self.device = device

    def validate(
        self,
        test_texts: Optional[list[str]] = None,
        max_length: int = 128,
        num_samples: int = 5,
    ) -> ValidationResult:
        """Run validation comparing ONNX and PyTorch outputs.

        Args:
            test_texts: Custom test inputs. Uses defaults if None.
            max_length: Max sequence length for inputs.
            num_samples: Number of test samples.

        Returns:
            ValidationResult with comparison metrics.
        """
        logger.info("Validating ONNX model against PyTorch reference")

        if test_texts is None:
            test_texts = _default_test_texts()
        test_texts = test_texts[:num_samples]

        tokenizer = AutoTokenizer.from_pretrained(
            self.pytorch_model_path, trust_remote_code=False
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        pytorch_model = AutoModelForCausalLM.from_pretrained(
            self.pytorch_model_path,
            torch_dtype=torch.float32,
            device_map=self.device,
            trust_remote_code=False,
        )
        pytorch_model.eval()

        ort_session = ort.InferenceSession(
            str(self.onnx_model_path),
            providers=["CPUExecutionProvider"],
        )

        all_max_abs: list[float] = []
        all_mean_abs: list[float] = []
        all_max_rel: list[float] = []
        all_cosine: list[float] = []
        total_mismatched = 0
        total_elements = 0

        for text in test_texts:
            encoded = tokenizer(
                text,
                return_tensors="pt",
                padding="max_length",
                max_length=max_length,
                truncation=True,
            )

            with torch.no_grad():
                pt_outputs = pytorch_model(
                    input_ids=encoded["input_ids"].to(self.device),
                    attention_mask=encoded["attention_mask"].to(self.device),
                )
                pt_logits = pt_outputs.logits.cpu().numpy()

            ort_inputs = {
                "input_ids": encoded["input_ids"].numpy(),
                "attention_mask": encoded["attention_mask"].numpy(),
            }
            ort_outputs = ort_session.run(None, ort_inputs)
            onnx_logits = ort_outputs[0]

            comparison = _compare_arrays(pt_logits, onnx_logits, self.atol, self.rtol)
            all_max_abs.append(comparison["max_absolute_error"])
            all_mean_abs.append(comparison["mean_absolute_error"])
            all_max_rel.append(comparison["max_relative_error"])
            all_cosine.append(comparison["cosine_similarity"])
            total_mismatched += comparison["num_mismatched"]
            total_elements += comparison["total_elements"]

        max_abs_error = max(all_max_abs) if all_max_abs else 0.0
        mean_abs_error = float(np.mean(all_mean_abs)) if all_mean_abs else 0.0
        max_rel_error = max(all_max_rel) if all_max_rel else 0.0
        avg_cosine = float(np.mean(all_cosine)) if all_cosine else 0.0

        is_valid = max_abs_error < self.atol * 10 and avg_cosine > 0.99

        result = ValidationResult(
            is_valid=is_valid,
            max_absolute_error=max_abs_error,
            mean_absolute_error=mean_abs_error,
            max_relative_error=max_rel_error,
            cosine_similarity=avg_cosine,
            num_mismatched_elements=total_mismatched,
            total_elements=total_elements,
            atol_used=self.atol,
            rtol_used=self.rtol,
            details={
                "num_test_samples": len(test_texts),
                "per_sample_max_abs": all_max_abs,
                "per_sample_cosine": all_cosine,
            },
        )

        if result.is_valid:
            logger.info(
                "Validation PASSED: max_abs=%.6f, cosine=%.6f",
                result.max_absolute_error,
                result.cosine_similarity,
            )
        else:
            logger.warning(
                "Validation FAILED: max_abs=%.6f, cosine=%.6f",
                result.max_absolute_error,
                result.cosine_similarity,
            )

        return result


def _compare_arrays(
    reference: np.ndarray,
    candidate: np.ndarray,
    atol: float,
    rtol: float,
) -> dict[str, Any]:
    """Compare two numpy arrays with detailed metrics.

    Args:
        reference: Reference (PyTorch) output.
        candidate: Candidate (ONNX) output.
        atol: Absolute tolerance.
        rtol: Relative tolerance.

    Returns:
        Dict with comparison metrics.
    """
    abs_diff = np.abs(reference - candidate)
    max_absolute_error = float(np.max(abs_diff))
    mean_absolute_error = float(np.mean(abs_diff))

    denom = np.maximum(np.abs(reference), 1e-10)
    rel_diff = abs_diff / denom
    max_relative_error = float(np.max(rel_diff))

    ref_flat = reference.flatten()
    cand_flat = candidate.flatten()
    cosine_similarity = float(
        np.dot(ref_flat, cand_flat)
        / (np.linalg.norm(ref_flat) * np.linalg.norm(cand_flat) + 1e-10)
    )

    close_mask = np.isclose(reference, candidate, atol=atol, rtol=rtol)
    num_mismatched = int(np.sum(~close_mask))

    return {
        "max_absolute_error": max_absolute_error,
        "mean_absolute_error": mean_absolute_error,
        "max_relative_error": max_relative_error,
        "cosine_similarity": cosine_similarity,
        "num_mismatched": num_mismatched,
        "total_elements": int(reference.size),
    }


def _default_test_texts() -> list[str]:
    """Return default texts for validation."""
    return [
        "The quick brown fox jumps over the lazy dog.",
        "Machine learning models can be optimized for inference.",
        "ONNX provides a common format for neural network models.",
        "Quantization reduces model size and improves latency.",
        "Transformer architectures have revolutionized NLP.",
    ]
