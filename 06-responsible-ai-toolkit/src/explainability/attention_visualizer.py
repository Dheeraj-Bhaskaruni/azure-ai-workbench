"""Attention map extraction, aggregation, and visualization with Plotly heatmaps."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import plotly.graph_objects as go
import torch
from transformers import AutoModel, AutoTokenizer

from src.config.logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class AttentionMaps:
    """Container for extracted attention maps."""

    tokens: list[str]
    layer_attentions: list[np.ndarray]  # List of (num_heads, seq_len, seq_len) arrays
    input_text: str

    @property
    def num_layers(self) -> int:
        return len(self.layer_attentions)

    @property
    def num_heads(self) -> int:
        return self.layer_attentions[0].shape[0] if self.layer_attentions else 0

    @property
    def seq_len(self) -> int:
        return len(self.tokens)


class AttentionVisualizer:
    """Extract and visualize transformer attention maps.

    Supports per-head, per-layer, and aggregated attention views.
    """

    def __init__(
        self,
        model_name: str = "bert-base-uncased",
        device: str = "cpu",
    ) -> None:
        self.model_name = model_name
        self.device = device
        self._tokenizer = AutoTokenizer.from_pretrained(model_name)
        self._model = AutoModel.from_pretrained(model_name, output_attentions=True)
        self._model.to(device)
        self._model.eval()
        logger.info("attention_visualizer_loaded", model=model_name)

    def extract(self, text: str) -> AttentionMaps:
        """Extract attention maps from the model for the given text.

        Args:
            text: Input text.

        Returns:
            AttentionMaps with per-layer attention weights.
        """
        inputs = self._tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        tokens = self._tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])

        with torch.no_grad():
            outputs = self._model(**inputs)

        attentions = outputs.attentions  # Tuple of (batch, heads, seq, seq)
        layer_attentions = [att[0].cpu().numpy() for att in attentions]

        return AttentionMaps(
            tokens=tokens,
            layer_attentions=layer_attentions,
            input_text=text,
        )

    def aggregate_heads(
        self,
        attention_maps: AttentionMaps,
        method: str = "mean",
    ) -> list[np.ndarray]:
        """Aggregate attention heads within each layer.

        Args:
            attention_maps: Extracted attention maps.
            method: Aggregation method: "mean", "max", or "sum".

        Returns:
            List of (seq_len, seq_len) arrays, one per layer.
        """
        result = []
        for layer_att in attention_maps.layer_attentions:
            if method == "mean":
                agg = np.mean(layer_att, axis=0)
            elif method == "max":
                agg = np.max(layer_att, axis=0)
            elif method == "sum":
                agg = np.sum(layer_att, axis=0)
            else:
                raise ValueError(f"Unknown aggregation method: {method}")
            result.append(agg)
        return result

    def aggregate_layers(
        self,
        attention_maps: AttentionMaps,
        method: str = "mean",
        layers: list[int] | None = None,
    ) -> np.ndarray:
        """Aggregate attention across layers (and heads).

        Args:
            attention_maps: Extracted attention maps.
            method: Aggregation method for both heads and layers.
            layers: Specific layer indices. None = all layers.

        Returns:
            (seq_len, seq_len) aggregated attention matrix.
        """
        head_agg = self.aggregate_heads(attention_maps, method)

        if layers is not None:
            selected = [head_agg[i] for i in layers if i < len(head_agg)]
        else:
            selected = head_agg

        stacked = np.stack(selected)
        if method == "mean":
            return np.mean(stacked, axis=0)
        elif method == "max":
            return np.max(stacked, axis=0)
        else:
            return np.sum(stacked, axis=0)

    def attention_rollout(self, attention_maps: AttentionMaps) -> np.ndarray:
        """Compute attention rollout across all layers.

        Multiplies attention matrices from bottom to top, adding residual connections.
        Based on Abnar & Zuidema (2020).

        Args:
            attention_maps: Extracted attention maps.

        Returns:
            (seq_len, seq_len) rolled-out attention matrix.
        """
        head_agg = self.aggregate_heads(attention_maps, method="mean")

        rollout = np.eye(attention_maps.seq_len)
        for layer_att in head_agg:
            # Add residual connection
            att_with_residual = 0.5 * layer_att + 0.5 * np.eye(attention_maps.seq_len)
            # Normalize
            att_with_residual = att_with_residual / att_with_residual.sum(axis=-1, keepdims=True)
            rollout = rollout @ att_with_residual

        return rollout

    def plot_heatmap(
        self,
        attention: np.ndarray,
        tokens: list[str],
        title: str = "Attention Heatmap",
    ) -> go.Figure:
        """Create a Plotly heatmap of attention weights.

        Args:
            attention: (seq_len, seq_len) attention matrix.
            tokens: Token labels.
            title: Chart title.

        Returns:
            Plotly Figure.
        """
        fig = go.Figure(
            data=go.Heatmap(
                z=attention,
                x=tokens,
                y=tokens,
                colorscale="Viridis",
                colorbar=dict(title="Attention"),
            )
        )
        fig.update_layout(
            title=title,
            xaxis_title="Key Tokens",
            yaxis_title="Query Tokens",
            template="plotly_white",
            height=max(400, len(tokens) * 25),
            width=max(500, len(tokens) * 25),
        )
        return fig

    def plot_layer_head(
        self,
        attention_maps: AttentionMaps,
        layer: int,
        head: int,
        title: str | None = None,
    ) -> go.Figure:
        """Plot attention for a specific layer and head.

        Args:
            attention_maps: Extracted attention maps.
            layer: Layer index.
            head: Head index.
            title: Optional title.

        Returns:
            Plotly Figure.
        """
        att = attention_maps.layer_attentions[layer][head]
        t = title or f"Layer {layer}, Head {head}"
        return self.plot_heatmap(att, attention_maps.tokens, t)

    def plot_aggregated(
        self,
        attention_maps: AttentionMaps,
        method: str = "mean",
        title: str = "Aggregated Attention",
    ) -> go.Figure:
        """Plot fully aggregated attention.

        Args:
            attention_maps: Extracted attention maps.
            method: Aggregation method.
            title: Chart title.

        Returns:
            Plotly Figure.
        """
        agg = self.aggregate_layers(attention_maps, method)
        return self.plot_heatmap(agg, attention_maps.tokens, title)

    def plot_rollout(
        self,
        attention_maps: AttentionMaps,
        title: str = "Attention Rollout",
    ) -> go.Figure:
        """Plot attention rollout.

        Args:
            attention_maps: Extracted attention maps.
            title: Chart title.

        Returns:
            Plotly Figure.
        """
        rollout = self.attention_rollout(attention_maps)
        return self.plot_heatmap(rollout, attention_maps.tokens, title)

    def token_importance(
        self,
        attention_maps: AttentionMaps,
        target_token_idx: int = 0,
    ) -> dict[str, float]:
        """Compute token importance scores based on attention to a target token.

        Args:
            attention_maps: Extracted attention maps.
            target_token_idx: Index of the target token (default: CLS token).

        Returns:
            Dict mapping token to its importance score.
        """
        rollout = self.attention_rollout(attention_maps)
        importance = rollout[target_token_idx]
        importance = importance / importance.sum()

        return {
            token: float(score)
            for token, score in zip(attention_maps.tokens, importance)
        }
