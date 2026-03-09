"""Token attribution methods: integrated gradients, attention rollout, gradient*input."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.config.logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class AttributionResult:
    """Result of token attribution."""

    tokens: list[str]
    attributions: list[float]
    method: str
    predicted_class: int
    predicted_score: float
    input_text: str

    @property
    def top_tokens(self) -> list[tuple[str, float]]:
        """Return tokens sorted by absolute attribution."""
        pairs = list(zip(self.tokens, self.attributions))
        pairs.sort(key=lambda x: abs(x[1]), reverse=True)
        return pairs

    def to_dict(self) -> dict[str, Any]:
        return {
            "tokens": self.tokens,
            "attributions": [round(a, 4) for a in self.attributions],
            "method": self.method,
            "predicted_class": self.predicted_class,
            "predicted_score": round(self.predicted_score, 4),
            "top_tokens": [(t, round(s, 4)) for t, s in self.top_tokens[:10]],
        }


class TokenAttributor:
    """Compute token-level attributions using multiple methods.

    Supports integrated gradients, attention rollout, and gradient*input.
    """

    def __init__(
        self,
        model_name: str = "bert-base-uncased",
        device: str = "cpu",
        num_integration_steps: int = 50,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.num_steps = num_integration_steps

        self._tokenizer = AutoTokenizer.from_pretrained(model_name)
        self._model = AutoModelForSequenceClassification.from_pretrained(
            model_name, output_attentions=True
        )
        self._model.to(device)
        self._model.eval()

        self._embeddings = self._model.get_input_embeddings()
        logger.info("token_attributor_loaded", model=model_name)

    def _get_inputs(self, text: str) -> dict[str, torch.Tensor]:
        inputs = self._tokenizer(
            text, return_tensors="pt", truncation=True, max_length=512
        )
        return {k: v.to(self.device) for k, v in inputs.items()}

    def _predict(
        self, inputs: dict[str, torch.Tensor]
    ) -> tuple[int, float, torch.Tensor]:
        """Get prediction and logits."""
        with torch.no_grad():
            outputs = self._model(**inputs)
        logits = outputs.logits[0]
        probs = torch.softmax(logits, dim=-1)
        pred_class = int(torch.argmax(probs).item())
        pred_score = float(probs[pred_class].item())
        return pred_class, pred_score, logits

    def integrated_gradients(
        self,
        text: str,
        target_class: int | None = None,
        num_steps: int | None = None,
    ) -> AttributionResult:
        """Compute integrated gradients for token attribution.

        Implements Sundararajan et al. (2017): attributes predictions to input
        features by integrating gradients along a path from baseline to input.

        Args:
            text: Input text.
            target_class: Target class index. If None, uses predicted class.
            num_steps: Number of integration steps.

        Returns:
            AttributionResult with per-token attributions.
        """
        steps = num_steps or self.num_steps
        inputs = self._get_inputs(text)
        tokens = self._tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])

        pred_class, pred_score, _ = self._predict(inputs)
        target = target_class if target_class is not None else pred_class

        # Get input embeddings
        input_embeds = self._embeddings(inputs["input_ids"]).detach()
        baseline_embeds = torch.zeros_like(input_embeds)

        # Compute integrated gradients
        integrated_grads = torch.zeros_like(input_embeds)

        for step in range(steps + 1):
            alpha = step / steps
            interpolated = baseline_embeds + alpha * (input_embeds - baseline_embeds)
            interpolated.requires_grad_(True)

            # Forward pass with interpolated embeddings
            model_inputs = {k: v for k, v in inputs.items() if k != "input_ids"}
            model_inputs["inputs_embeds"] = interpolated
            outputs = self._model(**model_inputs)
            logits = outputs.logits[0]

            # Backward
            target_logit = logits[target]
            target_logit.backward(retain_graph=True)

            if interpolated.grad is not None:
                integrated_grads += interpolated.grad.detach()
                interpolated.grad.zero_()

        # Average and multiply by input difference
        integrated_grads = (integrated_grads / (steps + 1)) * (input_embeds - baseline_embeds)

        # Sum over embedding dimensions for per-token scores
        token_attributions = integrated_grads.sum(dim=-1).squeeze(0).cpu().numpy()
        # Normalize
        max_attr = np.abs(token_attributions).max()
        if max_attr > 0:
            token_attributions = token_attributions / max_attr

        return AttributionResult(
            tokens=tokens,
            attributions=token_attributions.tolist(),
            method="integrated_gradients",
            predicted_class=pred_class,
            predicted_score=pred_score,
            input_text=text,
        )

    def gradient_input(
        self,
        text: str,
        target_class: int | None = None,
    ) -> AttributionResult:
        """Compute gradient * input attribution.

        A simpler alternative to integrated gradients that multiplies
        the gradient with respect to the input embeddings by the input itself.

        Args:
            text: Input text.
            target_class: Target class index.

        Returns:
            AttributionResult.
        """
        inputs = self._get_inputs(text)
        tokens = self._tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])

        pred_class, pred_score, _ = self._predict(inputs)
        target = target_class if target_class is not None else pred_class

        # Get embeddings with gradient tracking
        input_embeds = self._embeddings(inputs["input_ids"])
        input_embeds.retain_grad()

        model_inputs = {k: v for k, v in inputs.items() if k != "input_ids"}
        model_inputs["inputs_embeds"] = input_embeds
        outputs = self._model(**model_inputs)

        target_logit = outputs.logits[0][target]
        target_logit.backward()

        grads = input_embeds.grad.detach()
        # gradient * input
        attr = (grads * input_embeds.detach()).sum(dim=-1).squeeze(0).cpu().numpy()
        max_attr = np.abs(attr).max()
        if max_attr > 0:
            attr = attr / max_attr

        return AttributionResult(
            tokens=tokens,
            attributions=attr.tolist(),
            method="gradient_input",
            predicted_class=pred_class,
            predicted_score=pred_score,
            input_text=text,
        )

    def attention_rollout(
        self,
        text: str,
        target_token_idx: int = 0,
    ) -> AttributionResult:
        """Compute attention rollout attribution.

        Uses the attention rollout method (Abnar & Zuidema, 2020) to attribute
        the model's prediction to input tokens via accumulated attention flow.

        Args:
            text: Input text.
            target_token_idx: Token index to compute attribution for (default: CLS).

        Returns:
            AttributionResult.
        """
        inputs = self._get_inputs(text)
        tokens = self._tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])

        with torch.no_grad():
            outputs = self._model(**inputs, output_attentions=True)

        pred_class, pred_score, _ = self._predict(inputs)
        attentions = outputs.attentions

        seq_len = len(tokens)
        rollout = np.eye(seq_len)

        for layer_att in attentions:
            att = layer_att[0].cpu().numpy()
            avg_att = att.mean(axis=0)  # Average across heads
            att_with_residual = 0.5 * avg_att + 0.5 * np.eye(seq_len)
            att_with_residual = att_with_residual / att_with_residual.sum(axis=-1, keepdims=True)
            rollout = rollout @ att_with_residual

        # Attribution for target token
        attr = rollout[target_token_idx]
        attr = attr / attr.sum()

        return AttributionResult(
            tokens=tokens,
            attributions=attr.tolist(),
            method="attention_rollout",
            predicted_class=pred_class,
            predicted_score=pred_score,
            input_text=text,
        )

    def compare_methods(
        self,
        text: str,
        target_class: int | None = None,
    ) -> dict[str, AttributionResult]:
        """Run all attribution methods and compare results.

        Args:
            text: Input text.
            target_class: Target class.

        Returns:
            Dict mapping method name to its AttributionResult.
        """
        results = {}

        try:
            results["integrated_gradients"] = self.integrated_gradients(text, target_class)
        except Exception as exc:
            logger.warning("ig_failed", error=str(exc))

        try:
            results["gradient_input"] = self.gradient_input(text, target_class)
        except Exception as exc:
            logger.warning("grad_input_failed", error=str(exc))

        try:
            results["attention_rollout"] = self.attention_rollout(text)
        except Exception as exc:
            logger.warning("rollout_failed", error=str(exc))

        return results
