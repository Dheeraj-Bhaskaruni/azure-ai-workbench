"""Training callbacks for evaluation, checkpointing, monitoring, and logging.

Custom Trainer callbacks for fine-grained control over the training loop.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from transformers import (
    TrainerCallback,
    TrainerControl,
    TrainerState,
    TrainingArguments,
)

from src.config.logging_config import get_logger

logger = get_logger(__name__)


class EvalLoggingCallback(TrainerCallback):
    """Log evaluation metrics with structured logging."""

    def __init__(self, metrics_file: Optional[str] = None):
        self.metrics_file = metrics_file
        self.all_metrics: List[Dict[str, Any]] = []

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        if metrics:
            entry = {
                "step": state.global_step,
                "epoch": state.epoch,
                **metrics,
            }
            self.all_metrics.append(entry)

            logger.info(
                "eval_metrics",
                step=state.global_step,
                epoch=round(state.epoch, 2) if state.epoch else None,
                **{k: round(v, 6) if isinstance(v, float) else v for k, v in metrics.items()},
            )

            if self.metrics_file:
                self._save_metrics()

    def _save_metrics(self):
        path = Path(self.metrics_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.all_metrics, f, indent=2)


class EarlyStoppingCallback(TrainerCallback):
    """Early stopping with patience and minimum delta.

    Stops training when the monitored metric doesn't improve for
    a specified number of evaluation steps.
    """

    def __init__(
        self,
        patience: int = 5,
        min_delta: float = 0.001,
        metric_name: str = "eval_loss",
        greater_is_better: bool = False,
    ):
        self.patience = patience
        self.min_delta = min_delta
        self.metric_name = metric_name
        self.greater_is_better = greater_is_better
        self.best_value: Optional[float] = None
        self.wait_count: int = 0
        self.best_step: int = 0

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        if metrics is None or self.metric_name not in metrics:
            return

        current_value = metrics[self.metric_name]

        if self.best_value is None:
            self.best_value = current_value
            self.best_step = state.global_step
            return

        if self.greater_is_better:
            improved = current_value > self.best_value + self.min_delta
        else:
            improved = current_value < self.best_value - self.min_delta

        if improved:
            self.best_value = current_value
            self.best_step = state.global_step
            self.wait_count = 0
            logger.info(
                "early_stopping_improvement",
                metric=self.metric_name,
                value=round(current_value, 6),
                step=state.global_step,
            )
        else:
            self.wait_count += 1
            logger.info(
                "early_stopping_no_improvement",
                metric=self.metric_name,
                patience_remaining=self.patience - self.wait_count,
            )

            if self.wait_count >= self.patience:
                logger.info(
                    "early_stopping_triggered",
                    best_value=round(self.best_value, 6),
                    best_step=self.best_step,
                )
                control.should_training_stop = True


class CheckpointCallback(TrainerCallback):
    """Enhanced checkpoint callback with metadata saving."""

    def __init__(self, save_optimizer: bool = True, metadata: Optional[Dict] = None):
        self.save_optimizer = save_optimizer
        self.metadata = metadata or {}

    def on_save(self, args, state, control, **kwargs):
        checkpoint_dir = os.path.join(
            args.output_dir, f"checkpoint-{state.global_step}"
        )

        # Save additional metadata
        metadata = {
            "step": state.global_step,
            "epoch": state.epoch,
            "best_metric": state.best_metric,
            "best_model_checkpoint": state.best_model_checkpoint,
            **self.metadata,
        }

        metadata_path = os.path.join(checkpoint_dir, "training_metadata.json")
        if os.path.exists(checkpoint_dir):
            with open(metadata_path, "w") as f:
                json.dump(metadata, f, indent=2)

        logger.info(
            "checkpoint_saved",
            step=state.global_step,
            path=checkpoint_dir,
        )


class GPUMemoryCallback(TrainerCallback):
    """Monitor GPU memory usage during training."""

    def __init__(self, log_every_n_steps: int = 50):
        self.log_every_n_steps = log_every_n_steps
        self.peak_memory_mb: float = 0.0

    def on_step_end(self, args, state, control, **kwargs):
        if not torch.cuda.is_available():
            return

        if state.global_step % self.log_every_n_steps != 0:
            return

        allocated = torch.cuda.memory_allocated() / 1024 / 1024
        reserved = torch.cuda.memory_reserved() / 1024 / 1024
        peak = torch.cuda.max_memory_allocated() / 1024 / 1024

        self.peak_memory_mb = max(self.peak_memory_mb, peak)

        logger.info(
            "gpu_memory",
            step=state.global_step,
            allocated_mb=round(allocated, 2),
            reserved_mb=round(reserved, 2),
            peak_mb=round(peak, 2),
        )

    def on_train_end(self, args, state, control, **kwargs):
        if torch.cuda.is_available():
            logger.info(
                "gpu_memory_summary",
                peak_allocated_mb=round(self.peak_memory_mb, 2),
            )


class WandbMetricsCallback(TrainerCallback):
    """Enhanced Weights & Biases logging callback.

    Logs additional custom metrics, system info, and artifacts.
    """

    def __init__(
        self,
        project: str = "llm-fine-tuning",
        run_name: Optional[str] = None,
        tags: Optional[List[str]] = None,
        log_model: bool = False,
        extra_config: Optional[Dict] = None,
    ):
        self.project = project
        self.run_name = run_name
        self.tags = tags or []
        self.log_model = log_model
        self.extra_config = extra_config or {}
        self._initialized = False

    def _ensure_init(self, args):
        if self._initialized:
            return

        try:
            import wandb

            if wandb.run is None:
                wandb.init(
                    project=self.project,
                    name=self.run_name,
                    tags=self.tags,
                    config={
                        "learning_rate": args.learning_rate,
                        "batch_size": args.per_device_train_batch_size,
                        "gradient_accumulation": args.gradient_accumulation_steps,
                        "epochs": args.num_train_epochs,
                        **self.extra_config,
                    },
                )
            self._initialized = True
        except ImportError:
            logger.warning("wandb_not_available")

    def on_train_begin(self, args, state, control, **kwargs):
        self._ensure_init(args)

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not self._initialized or logs is None:
            return

        try:
            import wandb

            # Log GPU memory alongside training metrics
            if torch.cuda.is_available():
                logs["gpu_memory_allocated_mb"] = (
                    torch.cuda.memory_allocated() / 1024 / 1024
                )

            wandb.log(logs, step=state.global_step)
        except Exception:
            pass

    def on_train_end(self, args, state, control, **kwargs):
        if not self._initialized:
            return

        try:
            import wandb

            if self.log_model and wandb.run:
                artifact = wandb.Artifact(
                    name=f"model-{wandb.run.id}",
                    type="model",
                )
                artifact.add_dir(args.output_dir)
                wandb.log_artifact(artifact)

            wandb.finish()
        except Exception:
            pass


class TrainingSpeedCallback(TrainerCallback):
    """Track training speed metrics (samples/sec, tokens/sec)."""

    def __init__(self, log_every_n_steps: int = 50):
        self.log_every_n_steps = log_every_n_steps
        self._start_time: Optional[float] = None
        self._step_start_time: Optional[float] = None
        self._total_samples: int = 0

    def on_train_begin(self, args, state, control, **kwargs):
        self._start_time = time.time()

    def on_step_begin(self, args, state, control, **kwargs):
        self._step_start_time = time.time()

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step % self.log_every_n_steps != 0:
            return

        if self._start_time is None:
            return

        elapsed = time.time() - self._start_time
        samples_per_sec = (
            state.global_step
            * args.per_device_train_batch_size
            * args.gradient_accumulation_steps
        ) / elapsed

        logger.info(
            "training_speed",
            step=state.global_step,
            samples_per_sec=round(samples_per_sec, 2),
            elapsed_minutes=round(elapsed / 60, 2),
        )


def get_default_callbacks(
    settings=None,
    metrics_file: Optional[str] = None,
    early_stopping_patience: int = 5,
) -> List[TrainerCallback]:
    """Get a default set of training callbacks.

    Args:
        settings: Optional PipelineSettings for wandb config.
        metrics_file: Path to save evaluation metrics.
        early_stopping_patience: Patience for early stopping.

    Returns:
        List of configured callbacks.
    """
    callbacks = [
        EvalLoggingCallback(metrics_file=metrics_file),
        EarlyStoppingCallback(patience=early_stopping_patience),
        GPUMemoryCallback(log_every_n_steps=50),
        TrainingSpeedCallback(log_every_n_steps=50),
    ]

    if settings and settings.wandb:
        callbacks.append(
            WandbMetricsCallback(
                project=settings.wandb.project,
                run_name=settings.wandb.run_name,
                tags=settings.wandb.tags,
                log_model=settings.wandb.log_model,
            )
        )

    return callbacks
