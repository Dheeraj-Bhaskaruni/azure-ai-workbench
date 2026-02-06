"""CLI command for model benchmarking."""

from __future__ import annotations

from pathlib import Path

import typer

app = typer.Typer(no_args_is_help=True)


@app.command("run")
def benchmark(
    model: str = typer.Option(..., help="Model name or path"),
    num_samples: int = typer.Option(50, help="Number of benchmark samples"),
    max_new_tokens: int = typer.Option(128, help="Max tokens to generate per sample"),
    warmup_runs: int = typer.Option(3, help="Number of warmup runs"),
    device: str = typer.Option(None, help="Device: cuda, cpu, or auto-detect"),
    output_json: str = typer.Option(None, help="Save results to JSON file"),
) -> None:
    """Benchmark a model's inference performance."""
    import json

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from src.quantization.benchmark import benchmark_model

    typer.echo(f"Benchmarking {model}")
    typer.echo(f"  Samples: {num_samples}, Max tokens: {max_new_tokens}")

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    typer.echo(f"  Device: {device}")

    typer.echo("\nLoading model...")
    tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_obj = AutoModelForCausalLM.from_pretrained(
        model,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        device_map=device if device != "cpu" else None,
        trust_remote_code=False,
    )
    if device == "cpu":
        model_obj = model_obj.to(device)
    model_obj.eval()

    typer.echo("Running benchmark...")
    result = benchmark_model(
        model=model_obj,
        tokenizer=tokenizer,
        num_samples=num_samples,
        max_new_tokens=max_new_tokens,
        warmup_runs=warmup_runs,
        device=device,
    )

    typer.echo(f"\nResults:")
    typer.echo(f"  Latency p50:       {result.latency_p50_ms:.1f} ms")
    typer.echo(f"  Latency p95:       {result.latency_p95_ms:.1f} ms")
    typer.echo(f"  Latency p99:       {result.latency_p99_ms:.1f} ms")
    typer.echo(f"  Latency mean:      {result.latency_mean_ms:.1f} ms")
    typer.echo(f"  Throughput:        {result.throughput_tokens_per_sec:.1f} tokens/s")
    typer.echo(f"  Memory peak:       {result.memory_peak_mb:.0f} MB")
    typer.echo(f"  Model size:        {result.model_size_mb:.0f} MB")
    typer.echo(f"  Total tokens:      {result.total_tokens_generated}")

    if output_json:
        output_path = Path(output_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(
                {
                    "model": model,
                    "device": device,
                    "num_samples": num_samples,
                    "max_new_tokens": max_new_tokens,
                    "latency_p50_ms": result.latency_p50_ms,
                    "latency_p95_ms": result.latency_p95_ms,
                    "latency_p99_ms": result.latency_p99_ms,
                    "latency_mean_ms": result.latency_mean_ms,
                    "throughput_tokens_per_sec": result.throughput_tokens_per_sec,
                    "memory_peak_mb": result.memory_peak_mb,
                    "model_size_mb": result.model_size_mb,
                    "total_tokens_generated": result.total_tokens_generated,
                },
                f,
                indent=2,
            )
        typer.echo(f"\nResults saved to {output_json}")


@app.command("compare")
def compare(
    models: list[str] = typer.Option(..., help="Model paths to compare (repeat for multiple)"),
    num_samples: int = typer.Option(30, help="Number of benchmark samples"),
    max_new_tokens: int = typer.Option(128, help="Max tokens to generate"),
) -> None:
    """Compare multiple models side by side."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from src.quantization.benchmark import compare_models

    model_pairs: dict = {}
    for model_path in models:
        typer.echo(f"Loading: {model_path}")
        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=False)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        m = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map="auto" if torch.cuda.is_available() else None,
            trust_remote_code=False,
        )
        m.eval()
        name = Path(model_path).name or model_path
        model_pairs[name] = (m, tokenizer)

    typer.echo(f"\nComparing {len(model_pairs)} models...")
    results = compare_models(
        models=model_pairs,
        num_samples=num_samples,
        max_new_tokens=max_new_tokens,
    )

    typer.echo(f"\n{'Model':<30} {'p50 (ms)':<12} {'p95 (ms)':<12} {'p99 (ms)':<12} {'tok/s':<12} {'Memory (MB)':<12}")
    typer.echo("-" * 90)
    for name, result in results.items():
        typer.echo(
            f"{name:<30} {result.latency_p50_ms:<12.1f} {result.latency_p95_ms:<12.1f} "
            f"{result.latency_p99_ms:<12.1f} {result.throughput_tokens_per_sec:<12.1f} "
            f"{result.memory_peak_mb:<12.0f}"
        )
