"""Evaluation framework inspired by IBM's Unitxt for standardized LLM evaluation."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import yaml

from src.config.logging_config import get_logger
from src.evaluation.metrics import bleu_score, exact_match, f1_token, rouge_scores

logger = get_logger(__name__)

METRIC_REGISTRY: dict[str, Callable] = {
    "exact_match": exact_match,
    "f1_token": f1_token,
    "rouge1": lambda p, r: rouge_scores(p, r)["rouge1"],
    "rouge2": lambda p, r: rouge_scores(p, r)["rouge2"],
    "rougeL": lambda p, r: rouge_scores(p, r)["rougeL"],
    "bleu": lambda p, r: bleu_score(p, [r]),
}


@dataclass
class EvalRecipe:
    """An evaluation recipe defining dataset, task, metrics, and format."""

    name: str
    task: str
    dataset_path: str = ""
    metrics: list[str] = field(default_factory=lambda: ["exact_match"])
    input_field: str = "input"
    reference_field: str = "reference"
    format_template: str = "{input}"
    num_samples: int | None = None


@dataclass
class EvalResult:
    """Result of an evaluation recipe run."""

    recipe_name: str
    metrics: dict[str, float]
    num_samples: int
    per_sample: list[dict[str, Any]] = field(default_factory=list)


class UnitxtEvaluator:
    """Standardized evaluation framework with configurable recipes."""

    def __init__(self) -> None:
        self.recipes: dict[str, EvalRecipe] = {}
        self.metric_fns = dict(METRIC_REGISTRY)

    def register_metric(self, name: str, fn: Callable) -> None:
        """Register a custom metric function."""
        self.metric_fns[name] = fn

    def load_recipe(self, recipe: EvalRecipe) -> None:
        """Load an evaluation recipe."""
        self.recipes[recipe.name] = recipe
        logger.info("recipe_loaded", name=recipe.name, task=recipe.task)

    def load_recipe_from_yaml(self, path: str) -> EvalRecipe:
        """Load recipe from a YAML config file."""
        with open(path) as f:
            config = yaml.safe_load(f)
        recipe = EvalRecipe(**config)
        self.load_recipe(recipe)
        return recipe

    def prepare_data(
        self, recipe_name: str, dataset: list[dict[str, Any]]
    ) -> list[dict[str, str]]:
        """Prepare dataset according to recipe format."""
        recipe = self.recipes[recipe_name]
        prepared = []
        items = dataset[: recipe.num_samples] if recipe.num_samples else dataset
        for item in items:
            formatted_input = recipe.format_template.format(**item)
            prepared.append({
                "input": formatted_input,
                "reference": str(item.get(recipe.reference_field, "")),
                "raw": item,
            })
        return prepared

    def evaluate(
        self,
        recipe_name: str,
        predict_fn: Callable[[str], str],
        dataset: list[dict[str, Any]],
    ) -> EvalResult:
        """Run evaluation for a recipe."""
        recipe = self.recipes[recipe_name]
        prepared = self.prepare_data(recipe_name, dataset)

        all_scores: dict[str, list[float]] = {m: [] for m in recipe.metrics}
        per_sample = []

        for item in prepared:
            prediction = predict_fn(item["input"])
            reference = item["reference"]
            sample_scores = {}
            for metric_name in recipe.metrics:
                fn = self.metric_fns.get(metric_name)
                if fn:
                    score = fn(prediction, reference)
                    all_scores[metric_name].append(score)
                    sample_scores[metric_name] = score
            per_sample.append({
                "input": item["input"][:200],
                "prediction": prediction[:200],
                "reference": reference[:200],
                "scores": sample_scores,
            })

        avg_metrics = {
            name: sum(scores) / len(scores) if scores else 0.0
            for name, scores in all_scores.items()
        }
        logger.info("evaluation_complete", recipe=recipe_name, metrics=avg_metrics)
        return EvalResult(
            recipe_name=recipe_name,
            metrics=avg_metrics,
            num_samples=len(prepared),
            per_sample=per_sample,
        )

    def aggregate_results(self, results: list[EvalResult]) -> dict[str, Any]:
        """Aggregate results across multiple recipe evaluations."""
        summary: dict[str, Any] = {}
        all_scores = []
        for result in results:
            summary[result.recipe_name] = result.metrics
            all_scores.extend(result.metrics.values())
        summary["overall_average"] = sum(all_scores) / len(all_scores) if all_scores else 0.0
        return summary
