"""Training CLI command.

Supports LoRA, QLoRA, full fine-tuning, and DPO training strategies.
"""

from __future__ import annotations

from typing import Optional

import typer

app = typer.Typer(help="Training commands", no_args_is_help=True)


@app.command("run")
def train_model(
    config: str = typer.Option(..., "--config", "-c", help="Config YAML path"),
    resume: Optional[str] = typer.Option(None, help="Resume from checkpoint path"),
    override_lr: Optional[float] = typer.Option(None, help="Override learning rate"),
    override_epochs: Optional[float] = typer.Option(None, help="Override num epochs"),
    override_batch_size: Optional[int] = typer.Option(None, help="Override batch size"),
    no_eval: bool = typer.Option(False, help="Skip evaluation during training"),
    data_dir: Optional[str] = typer.Option(None, help="Pre-processed data directory"),
):
    """Run fine-tuning with the specified configuration."""
    from src.config.logging_config import bind_run_context, setup_logging
    from src.config.settings import TrainingStrategy, load_config
    from src.training.callbacks import get_default_callbacks

    setup_logging(log_level="INFO")

    typer.echo("Loading configuration...")
    overrides = {}
    if override_lr:
        overrides.setdefault("training", {})["learning_rate"] = override_lr
    if override_epochs:
        overrides.setdefault("training", {})["num_train_epochs"] = override_epochs
    if override_batch_size:
        overrides.setdefault("training", {})["per_device_train_batch_size"] = override_batch_size
    if resume:
        overrides.setdefault("training", {})["resume_from_checkpoint"] = resume

    settings = load_config(config, overrides=overrides if overrides else None)

    bind_run_context(
        run_id=f"train_{settings.training.strategy.value}",
        model_name=settings.model.name_or_path,
        strategy=settings.training.strategy.value,
    )

    # Load datasets
    typer.echo("Loading datasets...")
    if data_dir:
        from datasets import load_dataset
        from pathlib import Path

        train_ds = load_dataset("json", data_files=str(Path(data_dir) / "train.jsonl"), split="train")
        eval_ds = None
        val_path = Path(data_dir) / "validation.jsonl"
        if val_path.exists() and not no_eval:
            eval_ds = load_dataset("json", data_files=str(val_path), split="train")
    else:
        from src.data.dataset_loader import DatasetLoader
        from src.data.formatter import get_formatter
        from src.data.splitter import DatasetSplitter

        loader = DatasetLoader(settings.data)
        raw_dataset = loader.load()

        formatter = get_formatter(
            settings.data.format.value,
            system_prompt=settings.data.system_prompt,
            instruction_column=settings.data.instruction_column,
            input_column=settings.data.input_column,
            output_column=settings.data.output_column,
        )

        if "train" in raw_dataset:
            train_ds = formatter.format_dataset(raw_dataset["train"])
        else:
            first_key = next(iter(raw_dataset.keys()))
            train_ds = formatter.format_dataset(raw_dataset[first_key])

        eval_ds = None
        if "validation" in raw_dataset and not no_eval:
            eval_ds = formatter.format_dataset(raw_dataset["validation"])
        elif not no_eval:
            splitter = DatasetSplitter(
                val_ratio=settings.data.val_split_ratio,
                test_ratio=0.0,
                seed=settings.data.shuffle_seed,
            )
            splits = splitter.split(train_ds)
            train_ds = splits["train"]
            eval_ds = splits["validation"]

    # Callbacks
    callbacks = get_default_callbacks(
        settings=settings,
        metrics_file=f"{settings.training.output_dir}/training_metrics.json",
    )

    # Train
    strategy = settings.training.strategy
    if strategy in (TrainingStrategy.DPO, TrainingStrategy.IPO, TrainingStrategy.KTO):
        typer.echo(f"Starting {strategy.value} training...")
        from src.training.dpo_trainer import DPOFineTuner

        trainer = DPOFineTuner(settings)
        trainer.prepare()
        metrics = trainer.train(train_ds, eval_ds, callbacks=callbacks)
    else:
        typer.echo(f"Starting {strategy.value} fine-tuning...")
        from src.training.trainer import FineTuner

        finetuner = FineTuner(settings)
        finetuner.prepare()
        result = finetuner.train(train_ds, eval_ds, callbacks=callbacks)
        metrics = result.metrics

    typer.echo("\nTraining complete!")
    for key, value in metrics.items():
        if isinstance(value, float):
            typer.echo(f"  {key}: {value:.6f}")
        else:
            typer.echo(f"  {key}: {value}")


@app.command("hpo")
def hyperparameter_search(
    config: str = typer.Option(..., "--config", "-c", help="Base config YAML"),
    n_trials: int = typer.Option(20, help="Number of HPO trials"),
    timeout: int = typer.Option(3600, help="Timeout in seconds"),
    output: str = typer.Option("./hpo_results.json", help="Results output path"),
):
    """Run hyperparameter optimization with Optuna."""
    from src.config.logging_config import setup_logging
    from src.config.settings import load_config
    from src.training.hyperparameter_search import HPOConfig, HyperparameterSearcher

    setup_logging(log_level="INFO")

    settings = load_config(config)
    hpo_config = HPOConfig(n_trials=n_trials, timeout_seconds=timeout)

    searcher = HyperparameterSearcher(settings, hpo_config)

    typer.echo(f"Starting HPO with {n_trials} trials...")

    # Load data for HPO
    from src.data.dataset_loader import DatasetLoader
    from src.data.formatter import get_formatter

    loader = DatasetLoader(settings.data)
    raw = loader.load()
    formatter = get_formatter(settings.data.format.value)
    train_ds = formatter.format_dataset(raw["train"])
    eval_ds = formatter.format_dataset(raw["validation"]) if "validation" in raw else None

    results = searcher.search(train_ds, eval_ds)
    searcher.save_results(output)

    typer.echo(f"\nBest params: {results['best_params']}")
    typer.echo(f"Best value: {results['best_value']:.6f}")
