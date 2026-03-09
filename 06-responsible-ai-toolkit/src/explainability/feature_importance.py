"""Feature importance using LIME and SHAP for text classification."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from src.config.logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class FeatureImportanceResult:
    """Result of feature importance analysis."""

    method: str
    features: list[str]
    importances: list[float]
    predicted_class: int
    predicted_score: float
    input_text: str

    @property
    def top_features(self) -> list[tuple[str, float]]:
        pairs = sorted(
            zip(self.features, self.importances), key=lambda x: abs(x[1]), reverse=True
        )
        return pairs

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "features": self.features,
            "importances": [round(v, 4) for v in self.importances],
            "predicted_class": self.predicted_class,
            "predicted_score": round(self.predicted_score, 4),
            "top_features": [(f, round(v, 4)) for f, v in self.top_features[:15]],
        }


class LIMEExplainer:
    """LIME (Local Interpretable Model-agnostic Explanations) for text.

    Generates local explanations by perturbing the input and fitting
    a sparse linear model around the prediction.
    """

    def __init__(
        self,
        predict_fn: Callable[[list[str]], np.ndarray],
        num_samples: int = 5000,
        num_features: int = 10,
    ) -> None:
        """
        Args:
            predict_fn: Function that takes a list of texts and returns
                       an (N, num_classes) probability array.
            num_samples: Number of perturbed samples to generate.
            num_features: Number of top features to include.
        """
        self.predict_fn = predict_fn
        self.num_samples = num_samples
        self.num_features = num_features

    def explain(
        self,
        text: str,
        target_class: int | None = None,
    ) -> FeatureImportanceResult:
        """Generate a LIME explanation for a text prediction.

        Args:
            text: Input text.
            target_class: Class to explain. If None, uses predicted class.

        Returns:
            FeatureImportanceResult.
        """
        try:
            from lime.lime_text import LimeTextExplainer
        except ImportError:
            raise ImportError("Install lime: pip install lime")

        explainer = LimeTextExplainer(class_names=None)

        # Get the original prediction
        orig_probs = self.predict_fn([text])
        if orig_probs.ndim == 1:
            orig_probs = orig_probs.reshape(1, -1)
        pred_class = int(np.argmax(orig_probs[0]))
        pred_score = float(orig_probs[0][pred_class])
        target = target_class if target_class is not None else pred_class

        exp = explainer.explain_instance(
            text,
            self.predict_fn,
            num_features=self.num_features,
            num_samples=self.num_samples,
            labels=(target,),
        )

        feature_weights = exp.as_list(label=target)
        features = [fw[0] for fw in feature_weights]
        importances = [fw[1] for fw in feature_weights]

        return FeatureImportanceResult(
            method="LIME",
            features=features,
            importances=importances,
            predicted_class=pred_class,
            predicted_score=pred_score,
            input_text=text,
        )


class SHAPExplainer:
    """SHAP (SHapley Additive exPlanations) for text classification.

    Uses the Partition explainer for text data to compute Shapley values.
    """

    def __init__(
        self,
        predict_fn: Callable[[list[str]], np.ndarray],
        max_evals: int = 500,
    ) -> None:
        """
        Args:
            predict_fn: Function that takes a list of texts and returns
                       an (N, num_classes) probability array.
            max_evals: Maximum number of model evaluations.
        """
        self.predict_fn = predict_fn
        self.max_evals = max_evals

    def explain(
        self,
        text: str,
        target_class: int | None = None,
    ) -> FeatureImportanceResult:
        """Generate a SHAP explanation for a text prediction.

        Args:
            text: Input text.
            target_class: Class to explain.

        Returns:
            FeatureImportanceResult.
        """
        try:
            import shap
        except ImportError:
            raise ImportError("Install shap: pip install shap")

        # Get original prediction
        orig_probs = self.predict_fn([text])
        if orig_probs.ndim == 1:
            orig_probs = orig_probs.reshape(1, -1)
        pred_class = int(np.argmax(orig_probs[0]))
        pred_score = float(orig_probs[0][pred_class])
        target = target_class if target_class is not None else pred_class

        masker = shap.maskers.Text(tokenizer=r"\W+")
        explainer = shap.Explainer(self.predict_fn, masker, output_names=None)
        shap_values = explainer([text], max_evals=self.max_evals)

        # Extract values for target class
        if shap_values.values.ndim == 3:
            values = shap_values.values[0, :, target]
        else:
            values = shap_values.values[0]

        tokens = shap_values.data[0]
        if isinstance(tokens, str):
            tokens = text.split()

        features = list(tokens) if not isinstance(tokens, list) else tokens
        importances = values.tolist() if hasattr(values, "tolist") else list(values)

        return FeatureImportanceResult(
            method="SHAP",
            features=features,
            importances=importances,
            predicted_class=pred_class,
            predicted_score=pred_score,
            input_text=text,
        )


class FeatureImportanceAnalyzer:
    """Unified interface for LIME and SHAP feature importance."""

    def __init__(
        self,
        predict_fn: Callable[[list[str]], np.ndarray],
        lime_samples: int = 5000,
        shap_max_evals: int = 500,
    ) -> None:
        self.predict_fn = predict_fn
        self._lime = LIMEExplainer(predict_fn, num_samples=lime_samples)
        self._shap = SHAPExplainer(predict_fn, max_evals=shap_max_evals)

    def explain_lime(self, text: str, **kwargs) -> FeatureImportanceResult:
        return self._lime.explain(text, **kwargs)

    def explain_shap(self, text: str, **kwargs) -> FeatureImportanceResult:
        return self._shap.explain(text, **kwargs)

    def compare(
        self,
        text: str,
        target_class: int | None = None,
    ) -> dict[str, FeatureImportanceResult]:
        """Run both LIME and SHAP and compare results.

        Args:
            text: Input text.
            target_class: Class to explain.

        Returns:
            Dict mapping method name to its result.
        """
        results: dict[str, FeatureImportanceResult] = {}

        try:
            results["LIME"] = self._lime.explain(text, target_class)
        except Exception as exc:
            logger.warning("lime_failed", error=str(exc))

        try:
            results["SHAP"] = self._shap.explain(text, target_class)
        except Exception as exc:
            logger.warning("shap_failed", error=str(exc))

        return results
