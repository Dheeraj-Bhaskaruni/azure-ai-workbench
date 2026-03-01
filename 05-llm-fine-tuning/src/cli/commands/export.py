"""Model export CLI command.

Merge LoRA, convert formats, and push to HuggingFace Hub.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer

app = typer.Typer(help="Model export commands", no_args_is_help=True)


@app.command("merge")
def merge_lora(
    adapter_path: str = typer.Option(..., help="Path to LoRA adapter"),
    output_dir: str = typer.Option(..., "--output", "-o", help="Output directory"),
    base_model: Optional[str] = typer.Option(None, help="Base model path/name"),
    safe_merge: bool = typer.Option(True, help="Use safe merge"),
):
    """Merge LoRA adapter into base model."""
    from src.config.logging_config import setup_logging
    from src.models.export import ModelExporter

    setup_logging(log_level="INFO")

    typer.echo(f"Merging LoRA from {adapter_path}...")
    exporter = ModelExporter()
    result_path = exporter.merge_lora_and_save(
        adapter_path=adapter_path,
        output_dir=output_dir,
        base_model_path=base_model,
        safe_merge=safe_merge,
    )

    typer.echo(f"Merged model saved to {result_path}")


@app.command("gguf")
def convert_gguf(
    model_dir: str = typer.Option(..., help="HuggingFace model directory"),
    output: str = typer.Option(..., "--output", "-o", help="Output GGUF file path"),
    quantization: str = typer.Option("q4_k_m", help="Quantization type"),
    llama_cpp_path: Optional[str] = typer.Option(None, help="Path to llama.cpp"),
):
    """Convert model to GGUF format for llama.cpp."""
    from src.config.logging_config import setup_logging
    from src.models.export import ModelExporter

    setup_logging(log_level="INFO")

    typer.echo(f"Converting {model_dir} to GGUF ({quantization})...")
    exporter = ModelExporter()
    result_path = exporter.convert_to_gguf(
        model_dir=model_dir,
        output_path=output,
        quantization=quantization,
        llama_cpp_path=llama_cpp_path,
    )

    typer.echo(f"GGUF model saved to {result_path}")


@app.command("safetensors")
def save_safetensors(
    model_path: str = typer.Option(..., help="Model path"),
    output_dir: str = typer.Option(..., "--output", "-o", help="Output directory"),
):
    """Save model in SafeTensors format."""
    from src.config.logging_config import setup_logging
    from src.config.settings import ModelConfig
    from src.models.export import ModelExporter
    from src.models.model_loader import load_model, load_tokenizer

    setup_logging(log_level="INFO")

    mc = ModelConfig(name_or_path=model_path)
    model = load_model(mc)
    tokenizer = load_tokenizer(mc)

    exporter = ModelExporter(model=model, tokenizer=tokenizer)
    result_path = exporter.save_safetensors(output_dir)

    typer.echo(f"SafeTensors saved to {result_path}")


@app.command("push")
def push_to_hub(
    model_path: str = typer.Option(..., help="Local model path"),
    repo_id: str = typer.Option(..., help="HuggingFace repo ID (user/model-name)"),
    private: bool = typer.Option(False, help="Create private repository"),
    commit_message: str = typer.Option("Upload fine-tuned model", help="Commit message"),
    token: Optional[str] = typer.Option(None, help="HuggingFace token"),
):
    """Push model to HuggingFace Hub."""
    from src.config.logging_config import setup_logging
    from src.config.settings import ModelConfig
    from src.models.export import ModelExporter
    from src.models.model_loader import load_model, load_tokenizer

    setup_logging(log_level="INFO")

    mc = ModelConfig(name_or_path=model_path)
    model = load_model(mc)
    tokenizer = load_tokenizer(mc)

    exporter = ModelExporter(model=model, tokenizer=tokenizer)
    url = exporter.push_to_hub(
        repo_id=repo_id,
        commit_message=commit_message,
        private=private,
        token=token,
    )

    typer.echo(f"Model pushed to {url}")


@app.command("model-card")
def generate_model_card(
    config: str = typer.Option(..., "--config", "-c", help="Config YAML"),
    output: str = typer.Option("./MODEL_CARD.md", help="Output path"),
    eval_results: Optional[str] = typer.Option(None, help="Eval results JSON path"),
):
    """Generate a model card from configuration and results."""
    import json

    from src.config.logging_config import setup_logging
    from src.config.settings import load_config
    from src.models.model_card import ModelCardGenerator

    setup_logging(log_level="INFO")

    settings = load_config(config)

    eval_data = None
    if eval_results:
        with open(eval_results) as f:
            eval_data = json.load(f)

    generator = ModelCardGenerator(settings)
    card = generator.generate_from_settings(
        settings,
        eval_results=eval_data.get("metrics") if eval_data else None,
        benchmark_results=eval_data.get("benchmarks") if eval_data else None,
        safety_results=eval_data.get("safety") if eval_data else None,
        output_path=output,
    )

    typer.echo(f"Model card saved to {output}")
