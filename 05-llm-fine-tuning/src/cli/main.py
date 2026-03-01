"""CLI entry point for the LLM Fine-Tuning Pipeline.

Commands: prepare-data, train, evaluate, compare, export, dashboard.
"""

from __future__ import annotations

from typing import Optional

import typer

from src.cli.commands.evaluate import app as evaluate_app
from src.cli.commands.export import app as export_app
from src.cli.commands.prepare import app as prepare_app
from src.cli.commands.train import app as train_app

app = typer.Typer(
    name="llm-finetune",
    help="LLM Fine-Tuning Pipeline CLI",
    add_completion=True,
    no_args_is_help=True,
)

app.add_typer(prepare_app, name="prepare", help="Data preparation commands")
app.add_typer(train_app, name="train", help="Training commands")
app.add_typer(evaluate_app, name="evaluate", help="Evaluation commands")
app.add_typer(export_app, name="export", help="Model export commands")


@app.command()
def dashboard(
    output_dir: str = typer.Option("./outputs", help="Output directory to visualize"),
    port: int = typer.Option(8501, help="Streamlit port"),
):
    """Launch the Streamlit dashboard."""
    import subprocess
    import sys

    subprocess.run(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            "src/dashboard/app.py",
            "--server.port",
            str(port),
            "--",
            "--output-dir",
            output_dir,
        ]
    )


@app.command()
def compare(
    model_a: str = typer.Option(..., help="Path to model A"),
    model_b: str = typer.Option(..., help="Path to model B"),
    host: str = typer.Option("0.0.0.0", help="Server host"),
    port: int = typer.Option(8000, help="Server port"),
    model_a_name: str = typer.Option("Model A", help="Display name for model A"),
    model_b_name: str = typer.Option("Model B", help="Display name for model B"),
):
    """Launch the side-by-side comparison server."""
    import uvicorn

    from src.inference.comparison_server import create_comparison_app
    from src.models.model_loader import load_model, load_tokenizer
    from src.config.settings import ModelConfig

    typer.echo(f"Loading model A from {model_a}...")
    mc_a = ModelConfig(name_or_path=model_a)
    m_a = load_model(mc_a)
    t_a = load_tokenizer(mc_a)

    typer.echo(f"Loading model B from {model_b}...")
    mc_b = ModelConfig(name_or_path=model_b)
    m_b = load_model(mc_b)
    t_b = load_tokenizer(mc_b)

    comparison_app = create_comparison_app(
        model_a=m_a,
        model_b=m_b,
        tokenizer_a=t_a,
        tokenizer_b=t_b,
        model_a_name=model_a_name,
        model_b_name=model_b_name,
    )

    typer.echo(f"Starting comparison server at {host}:{port}")
    uvicorn.run(comparison_app, host=host, port=port)


@app.command()
def info(
    config: str = typer.Option(..., help="Config YAML path"),
):
    """Show configuration and memory estimates."""
    from src.config.settings import load_config
    from src.training.distributed import estimate_memory

    settings = load_config(config)

    typer.echo(f"Model: {settings.model.name_or_path}")
    typer.echo(f"Strategy: {settings.training.strategy.value}")
    typer.echo(f"Dataset: {settings.data.dataset_name or settings.data.dataset_path}")
    typer.echo(f"Effective Batch Size: {settings.effective_batch_size}")
    typer.echo(f"Max Seq Length: {settings.training.max_seq_length}")
    typer.echo()

    estimate = estimate_memory(
        settings.model.name_or_path,
        strategy=settings.training.strategy.value,
        num_gpus=settings.distributed.num_gpus,
        batch_size=settings.training.per_device_train_batch_size,
        max_seq_length=settings.training.max_seq_length,
        lora_r=settings.lora.r,
        quantization=settings.model.quantization.value,
        gradient_checkpointing=settings.model.gradient_checkpointing,
    )

    typer.echo("Memory Estimate:")
    typer.echo(f"  Model: {estimate.model_params_gb} GB")
    typer.echo(f"  Optimizer: {estimate.optimizer_states_gb} GB")
    typer.echo(f"  Gradients: {estimate.gradients_gb} GB")
    typer.echo(f"  Activations: {estimate.activations_gb} GB")
    typer.echo(f"  Total: {estimate.total_gb} GB")
    typer.echo(f"  Per GPU: {estimate.per_gpu_gb} GB")
    typer.echo(f"  Fits: {'Yes' if estimate.fits_in_memory else 'No'}")
    typer.echo(f"  Recommendation: {estimate.recommendation}")


def cli():
    """Entry point for the CLI."""
    app()


if __name__ == "__main__":
    cli()
