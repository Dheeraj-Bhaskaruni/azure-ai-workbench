"""DPO, IPO, and KTO training for preference alignment.

Implements Direct Preference Optimization and variants for aligning
language models with human preferences.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from datasets import Dataset

from src.config.logging_config import get_logger
from src.config.settings import PipelineSettings, TrainingStrategy

logger = get_logger(__name__)


class DPOFineTuner:
    """DPO/IPO/KTO trainer for preference-based alignment.

    Wraps TRL's DPOTrainer with pipeline configuration support.
    """

    def __init__(
        self,
        settings: PipelineSettings,
        model=None,
        ref_model=None,
        tokenizer=None,
    ):
        self.settings = settings
        self.model = model
        self.ref_model = ref_model
        self.tokenizer = tokenizer
        self.trainer = None

    def prepare(self) -> None:
        """Load model, reference model, and tokenizer."""
        if self.tokenizer is None:
            self._load_tokenizer()
        if self.model is None:
            self._load_model()
        if self.ref_model is None and not self.settings.dpo.reference_free:
            self._load_ref_model()

        logger.info(
            "dpo_prepared",
            strategy=self.settings.training.strategy.value,
            reference_free=self.settings.dpo.reference_free,
        )

    def train(
        self,
        train_dataset: Dataset,
        eval_dataset: Optional[Dataset] = None,
        callbacks: Optional[List] = None,
    ) -> Dict[str, Any]:
        """Run DPO/IPO/KTO training.

        Args:
            train_dataset: Dataset with prompt, chosen, rejected columns.
            eval_dataset: Optional evaluation dataset.
            callbacks: Optional trainer callbacks.

        Returns:
            Training metrics dict.
        """
        import time

        from trl import DPOConfig, DPOTrainer

        if self.model is None:
            self.prepare()

        # Validate dataset columns
        dpo_config = self.settings.dpo
        required_cols = [
            dpo_config.prompt_column,
            dpo_config.chosen_column,
            dpo_config.rejected_column,
        ]
        for col in required_cols:
            if col not in train_dataset.column_names:
                raise ValueError(
                    f"Missing required column '{col}' in dataset. "
                    f"Available: {train_dataset.column_names}"
                )

        # Determine loss type
        loss_type = dpo_config.loss_type
        strategy = self.settings.training.strategy
        if strategy == TrainingStrategy.IPO:
            loss_type = "ipo"
        elif strategy == TrainingStrategy.KTO:
            loss_type = "kto"

        # Build DPO training arguments
        tc = self.settings.training
        training_args = DPOConfig(
            output_dir=tc.output_dir,
            num_train_epochs=tc.num_train_epochs,
            max_steps=tc.max_steps,
            per_device_train_batch_size=tc.per_device_train_batch_size,
            per_device_eval_batch_size=tc.per_device_eval_batch_size,
            gradient_accumulation_steps=tc.gradient_accumulation_steps,
            learning_rate=tc.learning_rate,
            weight_decay=tc.weight_decay,
            warmup_ratio=tc.warmup_ratio,
            lr_scheduler_type=tc.lr_scheduler_type,
            max_grad_norm=tc.max_grad_norm,
            optim=tc.optim,
            bf16=tc.bf16,
            fp16=tc.fp16,
            logging_steps=tc.logging_steps,
            eval_steps=tc.eval_steps,
            save_steps=tc.save_steps,
            save_total_limit=tc.save_total_limit,
            evaluation_strategy=tc.eval_strategy,
            save_strategy=tc.save_strategy,
            load_best_model_at_end=tc.load_best_model_at_end,
            report_to=tc.report_to,
            seed=tc.seed,
            beta=dpo_config.beta,
            loss_type=loss_type,
            label_smoothing=dpo_config.label_smoothing,
            max_length=tc.max_seq_length,
            max_prompt_length=dpo_config.max_prompt_length,
            max_target_length=dpo_config.max_target_length,
            gradient_checkpointing=self.settings.model.gradient_checkpointing,
        )

        # Apply LoRA if strategy involves it
        peft_config = None
        if self.settings.training.strategy in (
            TrainingStrategy.DPO,
            TrainingStrategy.IPO,
            TrainingStrategy.KTO,
        ):
            if self.settings.lora.r > 0:
                from src.training.lora_config import create_lora_config

                peft_config = create_lora_config(
                    self.settings.lora,
                    model_name=self.settings.model.name_or_path,
                )

        # Create DPO trainer
        self.trainer = DPOTrainer(
            model=self.model,
            ref_model=self.ref_model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=self.tokenizer,
            peft_config=peft_config,
            callbacks=callbacks or [],
        )

        # Train
        logger.info("dpo_training_start", loss_type=loss_type, beta=dpo_config.beta)
        start_time = time.time()
        train_result = self.trainer.train()
        training_time = time.time() - start_time

        # Save
        self._save_model()

        metrics = train_result.metrics
        metrics["training_time_seconds"] = training_time

        if eval_dataset is not None:
            eval_metrics = self.trainer.evaluate()
            metrics.update(eval_metrics)

        logger.info(
            "dpo_training_complete",
            loss_type=loss_type,
            training_time=round(training_time, 2),
        )
        return metrics

    def _load_tokenizer(self) -> None:
        from transformers import AutoTokenizer

        mc = self.settings.model
        self.tokenizer = AutoTokenizer.from_pretrained(
            mc.name_or_path,
            revision=mc.revision,
            trust_remote_code=mc.trust_remote_code,
            padding_side="left",
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def _load_model(self) -> None:
        from src.models.model_loader import load_model

        self.model = load_model(self.settings)

    def _load_ref_model(self) -> None:
        from src.models.model_loader import load_model

        self.ref_model = load_model(self.settings)
        self.ref_model.eval()
        for param in self.ref_model.parameters():
            param.requires_grad = False
        logger.info("reference_model_loaded")

    def _save_model(self) -> None:
        output_dir = self.settings.training.output_dir
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        self.trainer.save_model(output_dir)
        self.tokenizer.save_pretrained(output_dir)
        logger.info("dpo_model_saved", path=output_dir)
