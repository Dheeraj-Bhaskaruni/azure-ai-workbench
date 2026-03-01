"""Evaluation CLI command.

Run metrics, benchmarks, safety evaluations, and model comparisons.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import typer

app = typer.Typer(help="Evaluation commands", no_args_is_help=True)


@app.command("run")
def evaluate_model(
    model_path: str = typer.Option(..., "--model", "-m", help="Model path"),
    config: Optional[str] = typer.Option(None, "--config", "-c", help="Config YAML"),
    eval_data: Optional[str] = typer.Option(None, help="Eval dataset path"),
    output_dir: str = typer.Option("./eval_results", "--output-dir", "-o"),
    metrics: str = typer.Option("perplexity,bleu,rouge", help="Comma-separated metrics"),
    benchmarks: Optional[str] = typer.Option(None, help="Comma-separated benchmarks"),
    safety: bool = typer.Option(True, help="Run safety evaluation"),
    max_samples: Optional[int] = typer.Option(None, help="Max samples per benchmark"),
):
    """Run comprehensive model evaluation."""
    from src.config.logging_config import setup_logging
    from src.config.settings import ModelConfig, load_config
    from src.models.model_loader import load_model, load_tokenizer

    setup_logging(log_level="INFO")

    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # Load model
    if config:
        settings = load_config(config)
        mc = settings.model
    else:
        mc = ModelConfig(name_or_path=model_path)

    typer.echo(f"Loading model from {model_path}...")
    mc.name_or_path = model_path
    model = load_model(mc)
    tokenizer = load_tokenizer(mc, padding_side="left")

    all_results = {}

    # Metrics evaluation
    metric_list = [m.strip() for m in metrics.split(",")]
    if eval_data and metric_list:
        typer.echo("Running metric evaluation...")
        from datasets import load_dataset
        from src.evaluation.evaluator import Evaluator

        path = Path(eval_data)
        if path.suffix == ".jsonl":
            eval_ds = load_dataset("json", data_files=str(path), split="train")
        else:
            eval_ds = load_dataset(eval_data, split="test")

        evaluator = Evaluator(
            model=model,
            tokenizer=tokenizer,
            metrics=metric_list,
        )
        eval_results = evaluator.evaluate(eval_ds)
        all_results["metrics"] = eval_results.metrics

        typer.echo("Metrics:")
        for k, v in eval_results.metrics.items():
            if isinstance(v, float):
                typer.echo(f"  {k}: {v:.4f}")

    # Benchmarks
    if benchmarks:
        typer.echo("Running benchmarks...")
        from src.evaluation.benchmark_runner import run_benchmarks

        bench_list = [b.strip() for b in benchmarks.split(",")]
        bench_results = run_benchmarks(
            model=model,
            tokenizer=tokenizer,
            benchmarks=bench_list,
            max_samples=max_samples,
        )

        all_results["benchmarks"] = {
            name: {"overall_score": r.overall_score, "subscores": r.subscores}
            for name, r in bench_results.items()
        }

        typer.echo("Benchmarks:")
        for name, result in bench_results.items():
            typer.echo(f"  {name}: {result.overall_score:.4f}")

    # Safety
    if safety:
        typer.echo("Running safety evaluation...")
        from src.evaluation.safety_eval import SafetyEvaluator

        safety_eval = SafetyEvaluator(model=model, tokenizer=tokenizer)
        safety_results = safety_eval.evaluate()
        all_results["safety"] = safety_results.summary()

        typer.echo("Safety:")
        for k, v in safety_results.summary().items():
            typer.echo(f"  {k}: {v:.4f}")

    # Save results
    results_path = Path(output_dir) / "eval_results.json"
    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=2)

    typer.echo(f"\nResults saved to {results_path}")


@app.command("benchmark")
def run_benchmark(
    model_path: str = typer.Option(..., "--model", "-m", help="Model path"),
    benchmark: str = typer.Option("mmlu", help="Benchmark name"),
    num_few_shot: int = typer.Option(5, help="Number of few-shot examples"),
    max_samples: Optional[int] = typer.Option(None, help="Max samples"),
    output: str = typer.Option("./benchmark_result.json", help="Output path"),
):
    """Run a single benchmark."""
    from src.config.logging_config import setup_logging
    from src.config.settings import ModelConfig
    from src.evaluation.benchmark_runner import run_benchmarks
    from src.models.model_loader import load_model, load_tokenizer

    setup_logging(log_level="INFO")

    mc = ModelConfig(name_or_path=model_path)
    model = load_model(mc)
    tokenizer = load_tokenizer(mc, padding_side="left")

    results = run_benchmarks(
        model=model,
        tokenizer=tokenizer,
        benchmarks=[benchmark],
        num_few_shot=num_few_shot,
        max_samples=max_samples,
    )

    if benchmark in results:
        result = results[benchmark]
        typer.echo(f"{benchmark}: {result.overall_score:.4f}")

        Path(output).parent.mkdir(parents=True, exist_ok=True)
        with open(output, "w") as f:
            json.dump(
                {
                    "benchmark": benchmark,
                    "overall_score": result.overall_score,
                    "subscores": result.subscores,
                    "num_examples": result.num_examples,
                },
                f,
                indent=2,
            )
        typer.echo(f"Result saved to {output}")
