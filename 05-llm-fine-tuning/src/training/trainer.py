"""Core fine-tuning trainer wrapping HuggingFace Trainer.

Orchestrates model loading, LoRA/QLoRA configuration, data collation,
training loop, and evaluation with full callback support.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Union

import torch
from datasets import Dataset, DatasetDict
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    PreTrainedModel,
    PreTrainedTokenizer,
    Trainer,
    TrainingArguments,
)

from src.config.logging_config import get_logger
from src.config.settings import PipelineSettings, TrainingStrategy

logger = get_logger(__name__)


@dataclass
class FineTuneResult:
    """Result of a fine-tuning run."""

    model_path: str
    metrics: Dict[str, float]
    best_checkpoint: Optional[str] = None
    training_time_seconds: float = 0.0
    total_steps: int = 0
    best_step: int = 0
    gpu_peak_memory_mb: float = 0.0


class FineTuner:
    """High-level fine-tuner orchestrating the entire training pipeline.

    Supports LoRA, QLoRA, full fine-tuning, and DPO strategies with
    automatic configuration based on PipelineSettings.
    """

    def __init__(
        self,
        settings: PipelineSettings,
        model: Optional[PreTrainedModel] = None,
        tokenizer: Optional[PreTrainedTokenizer] = None,
    ):
        self.settings = settings
        self.model = model
        self.tokenizer = tokenizer
        self.trainer: Optional[Trainer] = None

    def prepare(self) -> None:
        """Prepare model and tokenizer for training."""
        if self.tokenizer is None:
            self._load_tokenizer()
        if self.model is None:
            self._load_model()

        self._configure_model_for_training()

        if self.settings.training.strategy in (
            TrainingStrategy.LORA,
            TrainingStrategy.QLORA,
        ):
            self._apply_lora()

        trainable, total = self._count_parameters()
        logger.info(
            "model_prepared",
            trainable_params=trainable,
            total_params=total,
            trainable_pct=round(trainable / total * 100, 4) if total > 0 else 0,
        )

    def train(
        self,
        train_dataset: Dataset,
        eval_dataset: Optional[Dataset] = None,
        callbacks: Optional[List] = None,
    ) -> FineTuneResult:
        """Execute training.

        Args:
            train_dataset: Training dataset (must have 'text' column or be tokenized).
            eval_dataset: Evaluation dataset.
            callbacks: Optional list of Trainer callbacks.

        Returns:
            FineTuneResult with metrics and output paths.
        """
        import time

        if self.model is None:
            self.prepare()

        # Tokenize datasets
        train_dataset = self._tokenize_dataset(train_dataset)
        if eval_dataset is not None:
            eval_dataset = self._tokenize_dataset(eval_dataset)

        # Build training arguments
        training_args = self._build_training_args()

        # Data collator
        data_collator = DataCollatorForLanguageModeling(
            tokenizer=self.tokenizer,
            mlm=False,
        )

        # Create trainer
        self.trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            data_collator=data_collator,
            callbacks=callbacks or [],
        )

        # Train
        logger.info("training_start", strategy=self.settings.training.strategy.value)
        start_time = time.time()

        resume_checkpoint = self.settings.training.resume_from_checkpoint
        train_result = self.trainer.train(
            resume_from_checkpoint=resume_checkpoint
        )

        training_time = time.time() - start_time

        # Save
        self._save_model()

        # Collect metrics
        metrics = train_result.metrics
        metrics["training_time_seconds"] = training_time

        if eval_dataset is not None:
            eval_metrics = self.trainer.evaluate()
            metrics.update(eval_metrics)

        gpu_peak = 0.0
        if torch.cuda.is_available():
            gpu_peak = torch.cuda.max_memory_allocated() / 1024 / 1024

        result = FineTuneResult(
            model_path=self.settings.training.output_dir,
            metrics=metrics,
            best_checkpoint=self.trainer.state.best_model_checkpoint,
            training_time_seconds=training_time,
            total_steps=self.trainer.state.global_step,
            best_step=self.trainer.state.best_global_step if hasattr(self.trainer.state, "best_global_step") else 0,
            gpu_peak_memory_mb=gpu_peak,
        )

        logger.info(
            "training_complete",
            total_steps=result.total_steps,
            training_time=round(training_time, 2),
            gpu_peak_mb=round(gpu_peak, 2),
        )
        return result

    def _load_tokenizer(self) -> None:
        """Load and configure tokenizer."""
        mc = self.settings.model
        self.tokenizer = AutoTokenizer.from_pretrained(
            mc.name_or_path,
            revision=mc.revision,
            trust_remote_code=mc.trust_remote_code,
            padding_side="right",
        )

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        logger.info("tokenizer_loaded", vocab_size=self.tokenizer.vocab_size)

    def _load_model(self) -> None:
        """Load model with appropriate quantization and dtype."""
        from src.models.model_loader import load_model

        self.model = load_model(self.settings)

    def _configure_model_for_training(self) -> None:
        """Configure model settings for training."""
        if self.settings.model.gradient_checkpointing:
            self.model.gradient_checkpointing_enable()
            if hasattr(self.model, "enable_input_require_grads"):
                self.model.enable_input_require_grads()

        self.model.config.use_cache = False

    def _apply_lora(self) -> None:
        """Apply LoRA/QLoRA adapter to the model."""
        from src.training.lora_config import create_lora_config, create_qlora_config

        if self.settings.training.strategy == TrainingStrategy.QLORA:
            peft_config = create_qlora_config(self.settings.lora)
        else:
            peft_config = create_lora_config(self.settings.lora)

        from peft import get_peft_model

        self.model = get_peft_model(self.model, peft_config)
        self.model.print_trainable_parameters()

    def _tokenize_dataset(self, dataset: Dataset) -> Dataset:
        """Tokenize dataset for causal language modeling."""
        max_length = self.settings.training.max_seq_length

        if "input_ids" in dataset.column_names:
            return dataset

        def tokenize_fn(examples):
            tokenized = self.tokenizer(
                examples["text"],
                truncation=True,
                max_length=max_length,
                padding=False,
                return_attention_mask=True,
            )
            tokenized["labels"] = tokenized["input_ids"].copy()
            return tokenized

        tokenized = dataset.map(
            tokenize_fn,
            batched=True,
            num_proc=self.settings.data.preprocessing_num_workers,
            remove_columns=dataset.column_names,
            desc="Tokenizing",
        )

        return tokenized

    def _build_training_args(self) -> TrainingArguments:
        """Build HuggingFace TrainingArguments from settings."""
        tc = self.settings.training

        kwargs = {
            "output_dir": tc.output_dir,
            "num_train_epochs": tc.num_train_epochs,
            "max_steps": tc.max_steps,
            "per_device_train_batch_size": tc.per_device_train_batch_size,
            "per_device_eval_batch_size": tc.per_device_eval_batch_size,
            "gradient_accumulation_steps": tc.gradient_accumulation_steps,
            "learning_rate": tc.learning_rate,
            "weight_decay": tc.weight_decay,
            "warmup_ratio": tc.warmup_ratio,
            "warmup_steps": tc.warmup_steps,
            "lr_scheduler_type": tc.lr_scheduler_type,
            "max_grad_norm": tc.max_grad_norm,
            "optim": tc.optim,
            "bf16": tc.bf16,
            "fp16": tc.fp16,
            "tf32": tc.tf32,
            "logging_steps": tc.logging_steps,
            "eval_steps": tc.eval_steps if tc.eval_strategy == "steps" else None,
            "save_steps": tc.save_steps if tc.save_strategy == "steps" else None,
            "save_total_limit": tc.save_total_limit,
            "evaluation_strategy": tc.eval_strategy,
            "save_strategy": tc.save_strategy,
            "load_best_model_at_end": tc.load_best_model_at_end,
            "metric_for_best_model": tc.metric_for_best_model,
            "greater_is_better": tc.greater_is_better,
            "report_to": tc.report_to,
            "seed": tc.seed,
            "dataloader_num_workers": tc.dataloader_num_workers,
            "dataloader_pin_memory": tc.dataloader_pin_memory,
            "group_by_length": tc.group_by_length,
            "gradient_checkpointing": self.settings.model.gradient_checkpointing,
        }

        if tc.neftune_noise_alpha is not None:
            kwargs["neftune_noise_alpha"] = tc.neftune_noise_alpha

        # Distributed config
        dc = self.settings.distributed
        if dc.strategy == "fsdp" and dc.fsdp_config:
            kwargs["fsdp"] = "full_shard auto_wrap"
            kwargs["fsdp_config"] = dc.fsdp_config
        elif dc.strategy.startswith("deepspeed") and dc.deepspeed_config:
            kwargs["deepspeed"] = dc.deepspeed_config

        return TrainingArguments(**kwargs)

    def _save_model(self) -> None:
        """Save the trained model and tokenizer."""
        output_dir = self.settings.training.output_dir
        Path(output_dir).mkdir(parents=True, exist_ok=True)

        if self.settings.training.strategy in (
            TrainingStrategy.LORA,
            TrainingStrategy.QLORA,
        ):
            self.model.save_pretrained(output_dir)
        else:
            self.trainer.save_model(output_dir)

        self.tokenizer.save_pretrained(output_dir)
        logger.info("model_saved", path=output_dir)

    def _count_parameters(self):
        """Count trainable and total parameters."""
        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.model.parameters())
        return trainable, total
