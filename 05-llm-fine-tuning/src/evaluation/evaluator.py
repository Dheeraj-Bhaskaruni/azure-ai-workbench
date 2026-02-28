"""Model evaluation: perplexity, BLEU, ROUGE, BERTScore, and task-specific metrics.

Comprehensive evaluation suite for fine-tuned language models with
support for generation-based and likelihood-based metrics.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

import torch
from datasets import Dataset

from src.config.logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class EvalResults:
    """Evaluation results container."""

    metrics: Dict[str, float] = field(default_factory=dict)
    per_example_scores: List[Dict[str, float]] = field(default_factory=list)
    generated_texts: List[str] = field(default_factory=list)
    reference_texts: List[str] = field(default_factory=list)

    def summary(self) -> Dict[str, float]:
        return {k: round(v, 4) for k, v in self.metrics.items()}


class Evaluator:
    """Multi-metric evaluator for fine-tuned language models."""

    def __init__(
        self,
        model=None,
        tokenizer=None,
        metrics: Optional[List[str]] = None,
        device: str = "auto",
        batch_size: int = 8,
        max_length: int = 512,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.metrics = metrics or ["perplexity", "bleu", "rouge"]
        self.batch_size = batch_size
        self.max_length = max_length

        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

    def evaluate(
        self,
        dataset: Dataset,
        text_column: str = "text",
        reference_column: Optional[str] = None,
        instruction_column: Optional[str] = None,
    ) -> EvalResults:
        """Run all configured metrics on the dataset.

        Args:
            dataset: Evaluation dataset.
            text_column: Column with input text.
            reference_column: Column with reference outputs.
            instruction_column: Column with instructions (for generation).

        Returns:
            EvalResults with all metric scores.
        """
        results = EvalResults()

        for metric_name in self.metrics:
            try:
                if metric_name == "perplexity":
                    score = self.compute_perplexity(dataset, text_column)
                    results.metrics["perplexity"] = score
                elif metric_name == "bleu":
                    if reference_column:
                        score = self.compute_bleu(
                            dataset, instruction_column or text_column, reference_column
                        )
                        results.metrics.update(score)
                elif metric_name == "rouge":
                    if reference_column:
                        score = self.compute_rouge(
                            dataset, instruction_column or text_column, reference_column
                        )
                        results.metrics.update(score)
                elif metric_name == "bertscore":
                    if reference_column:
                        score = self.compute_bertscore(
                            dataset, instruction_column or text_column, reference_column
                        )
                        results.metrics.update(score)
                else:
                    logger.warning("unknown_metric", metric=metric_name)

            except Exception as e:
                logger.error("metric_error", metric=metric_name, error=str(e))
                results.metrics[f"{metric_name}_error"] = -1.0

        logger.info("evaluation_complete", metrics=results.summary())
        return results

    def compute_perplexity(
        self,
        dataset: Dataset,
        text_column: str = "text",
        stride: int = 512,
    ) -> float:
        """Compute perplexity on the dataset.

        Args:
            dataset: Evaluation dataset.
            text_column: Column containing text.
            stride: Stride for sliding window evaluation.

        Returns:
            Perplexity score.
        """
        self.model.eval()
        total_nll = 0.0
        total_tokens = 0

        with torch.no_grad():
            for example in dataset:
                text = str(example.get(text_column, ""))
                encodings = self.tokenizer(
                    text,
                    return_tensors="pt",
                    truncation=True,
                    max_length=self.max_length,
                )

                input_ids = encodings.input_ids.to(self.device)
                seq_len = input_ids.size(1)

                prev_end = 0
                for begin in range(0, seq_len, stride):
                    end = min(begin + self.max_length, seq_len)
                    target_len = end - prev_end

                    input_chunk = input_ids[:, begin:end]
                    target_chunk = input_chunk.clone()
                    target_chunk[:, :-target_len] = -100

                    outputs = self.model(input_chunk, labels=target_chunk)
                    total_nll += outputs.loss.item() * target_len
                    total_tokens += target_len

                    prev_end = end
                    if end == seq_len:
                        break

        perplexity = math.exp(total_nll / total_tokens) if total_tokens > 0 else float("inf")
        logger.info("perplexity_computed", perplexity=round(perplexity, 4))
        return perplexity

    def compute_bleu(
        self,
        dataset: Dataset,
        input_column: str,
        reference_column: str,
    ) -> Dict[str, float]:
        """Compute BLEU score using generated outputs vs references.

        Args:
            dataset: Evaluation dataset.
            input_column: Column with input prompts.
            reference_column: Column with reference outputs.

        Returns:
            Dict with bleu score.
        """
        import evaluate

        bleu_metric = evaluate.load("bleu")

        predictions, references = self._generate_and_collect(
            dataset, input_column, reference_column
        )

        results = bleu_metric.compute(
            predictions=predictions, references=references
        )

        return {
            "bleu": results["bleu"],
            "bleu_precisions": results.get("precisions", []),
        }

    def compute_rouge(
        self,
        dataset: Dataset,
        input_column: str,
        reference_column: str,
    ) -> Dict[str, float]:
        """Compute ROUGE scores.

        Args:
            dataset: Evaluation dataset.
            input_column: Column with input prompts.
            reference_column: Column with reference outputs.

        Returns:
            Dict with rouge1, rouge2, rougeL scores.
        """
        import evaluate

        rouge_metric = evaluate.load("rouge")

        predictions, references = self._generate_and_collect(
            dataset, input_column, reference_column
        )

        results = rouge_metric.compute(
            predictions=predictions, references=references
        )

        return {
            "rouge1": results["rouge1"],
            "rouge2": results["rouge2"],
            "rougeL": results["rougeL"],
        }

    def compute_bertscore(
        self,
        dataset: Dataset,
        input_column: str,
        reference_column: str,
        model_type: str = "microsoft/deberta-xlarge-mnli",
    ) -> Dict[str, float]:
        """Compute BERTScore.

        Args:
            dataset: Evaluation dataset.
            input_column: Column with input prompts.
            reference_column: Column with reference outputs.
            model_type: BERTScore model.

        Returns:
            Dict with precision, recall, f1.
        """
        import evaluate

        bertscore_metric = evaluate.load("bertscore")

        predictions, references = self._generate_and_collect(
            dataset, input_column, reference_column
        )

        results = bertscore_metric.compute(
            predictions=predictions,
            references=references,
            model_type=model_type,
        )

        return {
            "bertscore_precision": float(torch.tensor(results["precision"]).mean()),
            "bertscore_recall": float(torch.tensor(results["recall"]).mean()),
            "bertscore_f1": float(torch.tensor(results["f1"]).mean()),
        }

    def _generate_and_collect(
        self,
        dataset: Dataset,
        input_column: str,
        reference_column: str,
    ):
        """Generate predictions and collect references."""
        predictions = []
        references = []

        self.model.eval()
        with torch.no_grad():
            for example in dataset:
                prompt = str(example.get(input_column, ""))
                reference = str(example.get(reference_column, ""))

                inputs = self.tokenizer(
                    prompt,
                    return_tensors="pt",
                    truncation=True,
                    max_length=self.max_length,
                ).to(self.device)

                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=256,
                    do_sample=False,
                    temperature=1.0,
                )

                generated = self.tokenizer.decode(
                    outputs[0][inputs.input_ids.shape[1]:],
                    skip_special_tokens=True,
                )

                predictions.append(generated)
                references.append(reference)

        return predictions, references


def compute_task_metrics(
    predictions: List[str],
    references: List[str],
    task_type: str = "generation",
) -> Dict[str, float]:
    """Compute task-specific metrics.

    Args:
        predictions: Model predictions.
        references: Ground truth references.
        task_type: Task type (generation, classification, qa, summarization).

    Returns:
        Task-specific metrics.
    """
    if task_type == "classification":
        correct = sum(p.strip() == r.strip() for p, r in zip(predictions, references))
        return {
            "accuracy": correct / len(predictions) if predictions else 0.0,
            "total": len(predictions),
            "correct": correct,
        }

    elif task_type == "qa":
        from collections import Counter

        def _f1_score(pred: str, ref: str) -> float:
            pred_tokens = pred.lower().split()
            ref_tokens = ref.lower().split()
            common = Counter(pred_tokens) & Counter(ref_tokens)
            num_same = sum(common.values())
            if num_same == 0:
                return 0.0
            precision = num_same / len(pred_tokens) if pred_tokens else 0
            recall = num_same / len(ref_tokens) if ref_tokens else 0
            return 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

        f1_scores = [_f1_score(p, r) for p, r in zip(predictions, references)]
        exact_matches = sum(
            p.strip().lower() == r.strip().lower()
            for p, r in zip(predictions, references)
        )

        return {
            "f1": sum(f1_scores) / len(f1_scores) if f1_scores else 0.0,
            "exact_match": exact_matches / len(predictions) if predictions else 0.0,
        }

    return {}
