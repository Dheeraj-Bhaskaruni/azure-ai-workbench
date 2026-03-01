"""Data preparation CLI command.

Loads, formats, analyzes, and splits datasets for fine-tuning.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import typer

app = typer.Typer(help="Data preparation commands", no_args_is_help=True)


@app.command("run")
def prepare_data(
    config: str = typer.Option(..., "--config", "-c", help="Config YAML path"),
    output_dir: str = typer.Option("./data/processed", "--output-dir", "-o", help="Output directory"),
    analyze: bool = typer.Option(True, help="Run dataset analysis"),
    max_samples: Optional[int] = typer.Option(None, help="Max samples to process"),
):
    """Load, format, split, and analyze a dataset."""
    from src.config.logging_config import setup_logging
    from src.config.settings import load_config
    from src.data.analyzer import DatasetAnalyzer
    from src.data.dataset_loader import DatasetLoader
    from src.data.formatter import get_formatter
    from src.data.splitter import DatasetSplitter

    setup_logging(log_level="INFO")

    typer.echo("Loading configuration...")
    settings = load_config(config)

    if max_samples:
        settings.data.max_samples = max_samples

    # Load dataset
    typer.echo(f"Loading dataset: {settings.data.dataset_name or settings.data.dataset_path}")
    loader = DatasetLoader(settings.data)
    dataset = loader.load()

    # Format
    typer.echo(f"Formatting with {settings.data.format.value} format...")
    formatter = get_formatter(
        settings.data.format.value,
        system_prompt=settings.data.system_prompt,
        instruction_column=settings.data.instruction_column,
        input_column=settings.data.input_column,
        output_column=settings.data.output_column,
    )

    formatted = {}
    for split_name, ds in dataset.items():
        formatted[split_name] = formatter.format_dataset(
            ds, num_proc=settings.data.preprocessing_num_workers
        )

    # Split if needed
    if "validation" not in formatted and "train" in formatted:
        typer.echo("Splitting dataset...")
        splitter = DatasetSplitter(
            val_ratio=settings.data.val_split_ratio,
            test_ratio=settings.data.test_split_ratio,
            seed=settings.data.shuffle_seed,
        )
        split_result = splitter.split(formatted["train"])
        formatted.update(split_result)

    # Save
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    for split_name, ds in formatted.items():
        split_path = output_path / f"{split_name}.jsonl"
        ds.to_json(str(split_path))
        typer.echo(f"  {split_name}: {len(ds)} examples -> {split_path}")

    # Analyze
    if analyze and "train" in formatted:
        typer.echo("Analyzing dataset...")
        analyzer = DatasetAnalyzer(text_column="text")
        stats = analyzer.analyze(formatted["train"])

        stats_path = output_path / "dataset_stats.json"
        with open(stats_path, "w") as f:
            json.dump(stats.to_dict(), f, indent=2)
        typer.echo(f"Statistics saved to {stats_path}")

        typer.echo(f"  Examples: {stats.num_examples}")
        typer.echo(f"  Avg tokens: {stats.avg_tokens:.1f}")
        typer.echo(f"  Vocab size: {stats.vocab_size}")

    typer.echo("Data preparation complete!")


@app.command("analyze")
def analyze_data(
    data_path: str = typer.Option(..., help="Path to dataset file"),
    text_column: str = typer.Option("text", help="Text column name"),
    output: str = typer.Option("./dataset_stats.json", help="Output stats file"),
    max_samples: Optional[int] = typer.Option(None, help="Max samples to analyze"),
):
    """Analyze a dataset without processing."""
    from datasets import load_dataset

    from src.config.logging_config import setup_logging
    from src.data.analyzer import DatasetAnalyzer

    setup_logging(log_level="INFO")

    typer.echo(f"Loading {data_path}...")
    path = Path(data_path)
    if path.suffix == ".jsonl":
        ds = load_dataset("json", data_files=str(path), split="train")
    elif path.suffix == ".csv":
        ds = load_dataset("csv", data_files=str(path), split="train")
    elif path.suffix == ".parquet":
        ds = load_dataset("parquet", data_files=str(path), split="train")
    else:
        ds = load_dataset(data_path, split="train")

    analyzer = DatasetAnalyzer(
        text_column=text_column,
        max_samples=max_samples,
    )
    stats = analyzer.analyze(ds)

    Path(output).parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w") as f:
        json.dump(stats.to_dict(), f, indent=2)

    typer.echo(f"Analysis saved to {output}")
    typer.echo(f"  Examples: {stats.num_examples}")
    typer.echo(f"  Avg tokens: {stats.avg_tokens:.1f}")
    typer.echo(f"  P95 tokens: {stats.p95_tokens:.0f}")
