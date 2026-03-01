"""Batch inference with progress tracking and result aggregation.

Efficiently process large datasets through a fine-tuned model
with batching, progress bars, and output management.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import torch
from datasets import Dataset

from src.config.logging_config import get_logger
from src.inference.generator import GenerationResult, SamplingParams, TextGenerator

logger = get_logger(__name__)


class BatchInferenceRunner:
    """Run batch inference over datasets with progress tracking."""

    def __init__(
        self,
        generator: TextGenerator,
        batch_size: int = 8,
        params: Optional[SamplingParams] = None,
        show_progress: bool = True,
    ):
        self.generator = generator
        self.batch_size = batch_size
        self.params = params or SamplingParams()
        self.show_progress = show_progress

    def run(
        self,
        dataset: Dataset,
        input_column: str = "instruction",
        output_column: str = "generated_response",
        system_prompt: Optional[str] = None,
    ) -> Dataset:
        """Run batch inference on a dataset.

        Args:
            dataset: Input dataset.
            input_column: Column with input prompts.
            output_column: Column name for generated outputs.
            system_prompt: Optional system prompt.

        Returns:
            Dataset with generated responses added.
        """
        logger.info(
            "batch_inference_start",
            num_examples=len(dataset),
            batch_size=self.batch_size,
        )

        all_results: List[Dict[str, Any]] = []
        total_tokens = 0
        start_time = time.time()

        prompts = [str(ex.get(input_column, "")) for ex in dataset]

        # Process in batches
        try:
            from tqdm import tqdm
            iterator = tqdm(
                range(0, len(prompts), self.batch_size),
                desc="Generating",
                disable=not self.show_progress,
            )
        except ImportError:
            iterator = range(0, len(prompts), self.batch_size)

        for batch_start in iterator:
            batch_end = min(batch_start + self.batch_size, len(prompts))
            batch_prompts = prompts[batch_start:batch_end]

            if system_prompt:
                batch_prompts = [f"{system_prompt}\n\n{p}" for p in batch_prompts]

            try:
                results = self.generator.generate_batch(batch_prompts, self.params)
                for result in results:
                    all_results.append({
                        output_column: result.text,
                        "_tokens_generated": result.num_tokens_generated,
                        "_generation_time": result.generation_time_seconds,
                    })
                    total_tokens += result.num_tokens_generated
            except Exception as e:
                logger.error("batch_error", batch_start=batch_start, error=str(e))
                for _ in range(batch_end - batch_start):
                    all_results.append({
                        output_column: "",
                        "_tokens_generated": 0,
                        "_generation_time": 0,
                        "_error": str(e),
                    })

        total_time = time.time() - start_time

        # Add results to dataset
        generated_texts = [r[output_column] for r in all_results]
        result_dataset = dataset.add_column(output_column, generated_texts)

        logger.info(
            "batch_inference_complete",
            total_examples=len(dataset),
            total_tokens=total_tokens,
            total_time_seconds=round(total_time, 2),
            tokens_per_second=round(total_tokens / total_time, 2) if total_time > 0 else 0,
        )

        return result_dataset

    def run_from_file(
        self,
        input_path: str,
        output_path: str,
        input_column: str = "instruction",
        system_prompt: Optional[str] = None,
    ) -> str:
        """Run batch inference from a file and save results.

        Args:
            input_path: Input JSONL/JSON file path.
            output_path: Output file path.
            input_column: Column with input prompts.
            system_prompt: Optional system prompt.

        Returns:
            Output file path.
        """
        from datasets import load_dataset

        path = Path(input_path)
        if path.suffix == ".jsonl":
            dataset = load_dataset("json", data_files=str(path), split="train")
        elif path.suffix == ".json":
            dataset = load_dataset("json", data_files=str(path), split="train")
        elif path.suffix == ".csv":
            dataset = load_dataset("csv", data_files=str(path), split="train")
        else:
            raise ValueError(f"Unsupported input format: {path.suffix}")

        result_dataset = self.run(dataset, input_column, system_prompt=system_prompt)

        # Save results
        output_path_obj = Path(output_path)
        output_path_obj.parent.mkdir(parents=True, exist_ok=True)

        if output_path_obj.suffix == ".jsonl":
            with open(output_path, "w") as f:
                for example in result_dataset:
                    f.write(json.dumps(example) + "\n")
        elif output_path_obj.suffix == ".parquet":
            result_dataset.to_parquet(output_path)
        else:
            with open(output_path, "w") as f:
                json.dump(list(result_dataset), f, indent=2)

        logger.info("results_saved", path=output_path)
        return output_path

    def run_with_callback(
        self,
        prompts: List[str],
        callback: Callable[[int, GenerationResult], None],
    ) -> List[GenerationResult]:
        """Run inference with per-example callback.

        Args:
            prompts: Input prompts.
            callback: Called with (index, result) for each completion.

        Returns:
            List of GenerationResults.
        """
        results = []

        for i, prompt in enumerate(prompts):
            result = self.generator.generate(prompt, self.params)
            results.append(result)
            callback(i, result)

        return results
