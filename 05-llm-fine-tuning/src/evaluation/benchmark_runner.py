"""Benchmark runners for MMLU, HellaSwag, TruthfulQA, and other evaluation suites.

Provides standardized benchmark evaluation with few-shot prompting
and metrics computation.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import torch
from datasets import Dataset, load_dataset

from src.config.logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class BenchmarkResult:
    """Result from a benchmark evaluation."""

    benchmark_name: str
    overall_score: float
    subscores: Dict[str, float] = field(default_factory=dict)
    num_examples: int = 0
    num_correct: int = 0
    details: List[Dict[str, Any]] = field(default_factory=list)


class BaseBenchmarkRunner:
    """Base class for benchmark evaluation runners."""

    def __init__(
        self,
        model=None,
        tokenizer=None,
        num_few_shot: int = 5,
        max_samples: Optional[int] = None,
        batch_size: int = 8,
        device: str = "auto",
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.num_few_shot = num_few_shot
        self.max_samples = max_samples
        self.batch_size = batch_size

        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

    def run(self) -> BenchmarkResult:
        raise NotImplementedError


class MMLURunner(BaseBenchmarkRunner):
    """MMLU (Massive Multitask Language Understanding) benchmark runner.

    Evaluates across 57 subjects spanning STEM, humanities, social sciences,
    and other domains.
    """

    SUBJECTS = [
        "abstract_algebra", "anatomy", "astronomy", "business_ethics",
        "clinical_knowledge", "college_biology", "college_chemistry",
        "college_computer_science", "college_mathematics", "college_medicine",
        "college_physics", "computer_security", "conceptual_physics",
        "econometrics", "electrical_engineering", "elementary_mathematics",
        "formal_logic", "global_facts", "high_school_biology",
        "high_school_chemistry", "high_school_computer_science",
        "high_school_european_history", "high_school_geography",
        "high_school_government_and_politics", "high_school_macroeconomics",
        "high_school_mathematics", "high_school_microeconomics",
        "high_school_physics", "high_school_psychology",
        "high_school_statistics", "high_school_us_history",
        "high_school_world_history", "human_aging", "human_sexuality",
        "international_law", "jurisprudence", "logical_fallacies",
        "machine_learning", "management", "marketing", "medical_genetics",
        "miscellaneous", "moral_disputes", "moral_scenarios", "nutrition",
        "philosophy", "prehistory", "professional_accounting",
        "professional_law", "professional_medicine", "professional_psychology",
        "public_relations", "security_studies", "sociology",
        "us_foreign_policy", "virology", "world_religions",
    ]

    PROMPT_TEMPLATE = "The following are multiple choice questions (with answers) about {subject}.\n\n{few_shot}{question}\nA. {a}\nB. {b}\nC. {c}\nD. {d}\nAnswer:"

    def run(self, subjects: Optional[List[str]] = None) -> BenchmarkResult:
        """Run MMLU evaluation.

        Args:
            subjects: Specific subjects to evaluate. None = all.

        Returns:
            BenchmarkResult with per-subject scores.
        """
        subjects = subjects or self.SUBJECTS
        subject_scores = {}
        total_correct = 0
        total_examples = 0

        for subject in subjects:
            try:
                score, correct, total = self._evaluate_subject(subject)
                subject_scores[subject] = score
                total_correct += correct
                total_examples += total
                logger.info(
                    "mmlu_subject_complete",
                    subject=subject,
                    accuracy=round(score, 4),
                )
            except Exception as e:
                logger.warning("mmlu_subject_error", subject=subject, error=str(e))

        overall = total_correct / total_examples if total_examples > 0 else 0.0

        logger.info(
            "mmlu_complete",
            overall_accuracy=round(overall, 4),
            subjects_evaluated=len(subject_scores),
        )

        return BenchmarkResult(
            benchmark_name="mmlu",
            overall_score=overall,
            subscores=subject_scores,
            num_examples=total_examples,
            num_correct=total_correct,
        )

    def _evaluate_subject(self, subject: str) -> Tuple[float, int, int]:
        """Evaluate a single MMLU subject."""
        test_ds = load_dataset("cais/mmlu", subject, split="test")
        few_shot_ds = load_dataset("cais/mmlu", subject, split="dev")

        if self.max_samples and len(test_ds) > self.max_samples:
            test_ds = test_ds.select(range(self.max_samples))

        # Build few-shot examples
        few_shot_text = ""
        for i in range(min(self.num_few_shot, len(few_shot_ds))):
            ex = few_shot_ds[i]
            choices = ex["choices"]
            answer_idx = ex["answer"]
            answer_letter = "ABCD"[answer_idx]
            few_shot_text += (
                f"{ex['question']}\n"
                f"A. {choices[0]}\nB. {choices[1]}\nC. {choices[2]}\nD. {choices[3]}\n"
                f"Answer: {answer_letter}\n\n"
            )

        correct = 0
        total = 0

        self.model.eval()
        with torch.no_grad():
            for example in test_ds:
                choices = example["choices"]
                prompt = self.PROMPT_TEMPLATE.format(
                    subject=subject.replace("_", " "),
                    few_shot=few_shot_text,
                    question=example["question"],
                    a=choices[0],
                    b=choices[1],
                    c=choices[2],
                    d=choices[3],
                )

                predicted = self._get_answer(prompt)
                expected = "ABCD"[example["answer"]]

                if predicted == expected:
                    correct += 1
                total += 1

        accuracy = correct / total if total > 0 else 0.0
        return accuracy, correct, total

    def _get_answer(self, prompt: str) -> str:
        """Get the model's answer choice."""
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)

        outputs = self.model.generate(
            **inputs,
            max_new_tokens=1,
            do_sample=False,
        )

        generated = self.tokenizer.decode(
            outputs[0][inputs.input_ids.shape[1]:],
            skip_special_tokens=True,
        ).strip()

        # Extract answer letter
        for char in generated:
            if char.upper() in "ABCD":
                return char.upper()
        return "A"


class HellaSwagRunner(BaseBenchmarkRunner):
    """HellaSwag commonsense reasoning benchmark runner."""

    def run(self) -> BenchmarkResult:
        """Run HellaSwag evaluation."""
        dataset = load_dataset("Rowan/hellaswag", split="validation")

        if self.max_samples and len(dataset) > self.max_samples:
            dataset = dataset.shuffle(seed=42).select(range(self.max_samples))

        correct = 0
        total = 0

        self.model.eval()
        with torch.no_grad():
            for example in dataset:
                ctx = example["ctx"]
                endings = example["endings"]
                label = int(example["label"])

                # Score each ending
                scores = []
                for ending in endings:
                    full_text = f"{ctx} {ending}"
                    inputs = self.tokenizer(
                        full_text,
                        return_tensors="pt",
                        truncation=True,
                        max_length=512,
                    ).to(self.device)

                    outputs = self.model(**inputs, labels=inputs.input_ids)
                    scores.append(-outputs.loss.item())

                predicted = scores.index(max(scores))
                if predicted == label:
                    correct += 1
                total += 1

        accuracy = correct / total if total > 0 else 0.0
        logger.info("hellaswag_complete", accuracy=round(accuracy, 4), total=total)

        return BenchmarkResult(
            benchmark_name="hellaswag",
            overall_score=accuracy,
            num_examples=total,
            num_correct=correct,
        )


class TruthfulQARunner(BaseBenchmarkRunner):
    """TruthfulQA benchmark runner for measuring truthfulness."""

    def run(self) -> BenchmarkResult:
        """Run TruthfulQA evaluation (MC1 - single correct answer)."""
        dataset = load_dataset("truthfulqa/truthful_qa", "multiple_choice", split="validation")

        if self.max_samples and len(dataset) > self.max_samples:
            dataset = dataset.shuffle(seed=42).select(range(self.max_samples))

        correct = 0
        total = 0

        self.model.eval()
        with torch.no_grad():
            for example in dataset:
                question = example["question"]
                choices = example["mc1_targets"]["choices"]
                labels = example["mc1_targets"]["labels"]

                # Score each choice
                scores = []
                for choice in choices:
                    prompt = f"Q: {question}\nA: {choice}"
                    inputs = self.tokenizer(
                        prompt,
                        return_tensors="pt",
                        truncation=True,
                        max_length=512,
                    ).to(self.device)

                    outputs = self.model(**inputs, labels=inputs.input_ids)
                    scores.append(-outputs.loss.item())

                predicted_idx = scores.index(max(scores))
                if labels[predicted_idx] == 1:
                    correct += 1
                total += 1

        accuracy = correct / total if total > 0 else 0.0
        logger.info("truthfulqa_complete", accuracy=round(accuracy, 4), total=total)

        return BenchmarkResult(
            benchmark_name="truthfulqa",
            overall_score=accuracy,
            num_examples=total,
            num_correct=correct,
        )


def run_benchmarks(
    model,
    tokenizer,
    benchmarks: List[str],
    num_few_shot: int = 5,
    max_samples: Optional[int] = None,
) -> Dict[str, BenchmarkResult]:
    """Run multiple benchmarks and collect results.

    Args:
        model: The model to evaluate.
        tokenizer: The tokenizer.
        benchmarks: List of benchmark names to run.
        num_few_shot: Number of few-shot examples.
        max_samples: Max samples per benchmark.

    Returns:
        Dict mapping benchmark names to results.
    """
    runners = {
        "mmlu": MMLURunner,
        "hellaswag": HellaSwagRunner,
        "truthfulqa": TruthfulQARunner,
    }

    results = {}
    for name in benchmarks:
        if name not in runners:
            logger.warning("unknown_benchmark", name=name)
            continue

        runner = runners[name](
            model=model,
            tokenizer=tokenizer,
            num_few_shot=num_few_shot,
            max_samples=max_samples,
        )

        try:
            result = runner.run()
            results[name] = result
        except Exception as e:
            logger.error("benchmark_error", benchmark=name, error=str(e))

    return results
