"""Configuration settings for the LLM Fine-Tuning Pipeline.

Uses pydantic-settings BaseSettings for environment variable loading,
validation, and YAML config file support.
"""

from __future__ import annotations

import os
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class QuantizationType(str, Enum):
    NONE = "none"
    INT8 = "int8"
    INT4 = "int4"
    GPTQ = "gptq"
    AWQ = "awq"


class TrainingStrategy(str, Enum):
    LORA = "lora"
    QLORA = "qlora"
    FULL = "full"
    DPO = "dpo"
    IPO = "ipo"
    KTO = "kto"


class DataFormat(str, Enum):
    ALPACA = "alpaca"
    CHATML = "chatml"
    LLAMA = "llama"
    DPO = "dpo"
    RAW = "raw"


class ModelConfig(BaseModel):
    """Model loading and architecture configuration."""

    name_or_path: str = Field(
        default="meta-llama/Llama-2-7b-hf",
        description="HuggingFace model name or local path",
    )
    revision: Optional[str] = Field(default=None, description="Model revision/branch")
    trust_remote_code: bool = Field(default=False)
    torch_dtype: str = Field(
        default="bfloat16", description="Model dtype: float16, bfloat16, float32"
    )
    attn_implementation: Optional[str] = Field(
        default="flash_attention_2",
        description="Attention implementation: eager, sdpa, flash_attention_2",
    )
    quantization: QuantizationType = Field(default=QuantizationType.NONE)
    device_map: Union[str, Dict[str, Any]] = Field(default="auto")
    max_memory: Optional[Dict[str, str]] = Field(
        default=None, description="Per-device memory limits, e.g. {'0': '24GiB'}"
    )
    use_cache: bool = Field(default=False, description="Disable for training")
    gradient_checkpointing: bool = Field(default=True)

    @field_validator("torch_dtype")
    @classmethod
    def validate_dtype(cls, v: str) -> str:
        allowed = {"float16", "bfloat16", "float32", "auto"}
        if v not in allowed:
            raise ValueError(f"torch_dtype must be one of {allowed}")
        return v


class LoRAConfig(BaseModel):
    """Low-Rank Adaptation configuration."""

    r: int = Field(default=16, ge=1, le=256, description="LoRA rank")
    lora_alpha: int = Field(default=32, description="LoRA alpha scaling factor")
    lora_dropout: float = Field(default=0.05, ge=0.0, le=1.0)
    target_modules: Optional[List[str]] = Field(
        default=None,
        description="Target modules. None = auto-detect based on model architecture",
    )
    bias: str = Field(default="none", description="Bias training: none, all, lora_only")
    task_type: str = Field(default="CAUSAL_LM")
    modules_to_save: Optional[List[str]] = Field(
        default=None, description="Additional modules to train fully"
    )
    use_rslora: bool = Field(default=False, description="Rank-stabilized LoRA")
    use_dora: bool = Field(default=False, description="Weight-Decomposed LoRA")

    @field_validator("bias")
    @classmethod
    def validate_bias(cls, v: str) -> str:
        if v not in {"none", "all", "lora_only"}:
            raise ValueError("bias must be none, all, or lora_only")
        return v


class TrainingConfig(BaseModel):
    """Training hyperparameters and strategy."""

    strategy: TrainingStrategy = Field(default=TrainingStrategy.LORA)
    output_dir: str = Field(default="./outputs")
    num_train_epochs: float = Field(default=3.0, gt=0)
    max_steps: int = Field(default=-1, description="-1 = use num_train_epochs")
    per_device_train_batch_size: int = Field(default=4, ge=1)
    per_device_eval_batch_size: int = Field(default=8, ge=1)
    gradient_accumulation_steps: int = Field(default=4, ge=1)
    learning_rate: float = Field(default=2e-4, gt=0)
    weight_decay: float = Field(default=0.01, ge=0)
    warmup_ratio: float = Field(default=0.03, ge=0, le=1)
    warmup_steps: int = Field(default=0, ge=0)
    lr_scheduler_type: str = Field(default="cosine")
    max_grad_norm: float = Field(default=1.0, ge=0)
    optim: str = Field(default="adamw_torch")
    bf16: bool = Field(default=True)
    fp16: bool = Field(default=False)
    tf32: bool = Field(default=True)
    logging_steps: int = Field(default=10, ge=1)
    eval_steps: int = Field(default=100, ge=1)
    save_steps: int = Field(default=200, ge=1)
    save_total_limit: int = Field(default=3, ge=1)
    eval_strategy: str = Field(default="steps")
    save_strategy: str = Field(default="steps")
    load_best_model_at_end: bool = Field(default=True)
    metric_for_best_model: str = Field(default="eval_loss")
    greater_is_better: bool = Field(default=False)
    report_to: List[str] = Field(default_factory=lambda: ["tensorboard", "wandb"])
    seed: int = Field(default=42)
    dataloader_num_workers: int = Field(default=4)
    dataloader_pin_memory: bool = Field(default=True)
    group_by_length: bool = Field(default=True)
    packing: bool = Field(default=False, description="Pack sequences for efficiency")
    max_seq_length: int = Field(default=2048, ge=64)
    neftune_noise_alpha: Optional[float] = Field(
        default=None, description="NEFTune noise alpha for regularization"
    )
    resume_from_checkpoint: Optional[str] = Field(default=None)

    @model_validator(mode="after")
    def validate_precision(self) -> "TrainingConfig":
        if self.bf16 and self.fp16:
            raise ValueError("Cannot enable both bf16 and fp16")
        return self


class DataConfig(BaseModel):
    """Dataset loading and preprocessing configuration."""

    dataset_name: Optional[str] = Field(
        default=None, description="HuggingFace dataset name"
    )
    dataset_path: Optional[str] = Field(
        default=None, description="Local dataset path (JSONL, CSV, Parquet)"
    )
    dataset_split: str = Field(default="train")
    format: DataFormat = Field(default=DataFormat.ALPACA)
    text_column: str = Field(default="text")
    instruction_column: str = Field(default="instruction")
    input_column: str = Field(default="input")
    output_column: str = Field(default="output")
    system_prompt: Optional[str] = Field(default=None)
    max_samples: Optional[int] = Field(default=None, ge=1)
    val_split_ratio: float = Field(default=0.1, ge=0, le=0.5)
    test_split_ratio: float = Field(default=0.05, ge=0, le=0.5)
    preprocessing_num_workers: int = Field(default=4)
    shuffle: bool = Field(default=True)
    shuffle_seed: int = Field(default=42)
    streaming: bool = Field(default=False)
    filter_min_length: int = Field(default=0, ge=0)
    filter_max_length: Optional[int] = Field(default=None)
    dedup: bool = Field(default=True, description="Remove duplicate examples")

    @model_validator(mode="after")
    def validate_source(self) -> "DataConfig":
        if not self.dataset_name and not self.dataset_path:
            raise ValueError("Either dataset_name or dataset_path must be provided")
        return self


class DPOConfig(BaseModel):
    """DPO/RLHF-specific configuration."""

    beta: float = Field(default=0.1, gt=0, description="DPO temperature parameter")
    loss_type: str = Field(
        default="sigmoid", description="Loss type: sigmoid, hinge, ipo, kto"
    )
    reference_free: bool = Field(default=False)
    chosen_column: str = Field(default="chosen")
    rejected_column: str = Field(default="rejected")
    prompt_column: str = Field(default="prompt")
    max_prompt_length: int = Field(default=512)
    max_target_length: int = Field(default=1024)
    label_smoothing: float = Field(default=0.0, ge=0, le=0.5)


class EvalConfig(BaseModel):
    """Evaluation configuration."""

    eval_dataset: Optional[str] = Field(default=None)
    metrics: List[str] = Field(
        default_factory=lambda: ["perplexity", "bleu", "rouge", "bertscore"]
    )
    benchmarks: List[str] = Field(
        default_factory=lambda: ["mmlu", "hellaswag", "truthfulqa"]
    )
    num_few_shot: int = Field(default=5, ge=0)
    batch_size: int = Field(default=8, ge=1)
    max_samples_per_benchmark: Optional[int] = Field(default=None)
    llm_judge_model: Optional[str] = Field(default="gpt-4")
    safety_eval: bool = Field(default=True)
    generate_model_card: bool = Field(default=True)


class WandbConfig(BaseModel):
    """Weights & Biases configuration."""

    project: str = Field(default="llm-fine-tuning")
    entity: Optional[str] = Field(default=None)
    run_name: Optional[str] = Field(default=None)
    tags: List[str] = Field(default_factory=list)
    log_model: bool = Field(default=False)


class DistributedConfig(BaseModel):
    """Distributed training configuration."""

    strategy: str = Field(
        default="auto", description="auto, fsdp, deepspeed_zero2, deepspeed_zero3"
    )
    num_gpus: int = Field(default=1, ge=1)
    fsdp_config: Optional[Dict[str, Any]] = Field(default=None)
    deepspeed_config: Optional[str] = Field(
        default=None, description="Path to DeepSpeed JSON config"
    )


class PipelineSettings(BaseSettings):
    """Root configuration aggregating all pipeline settings.

    Loads from environment variables with FINETUNE_ prefix and supports
    YAML config file loading.
    """

    model_config = SettingsConfigDict(
        env_prefix="FINETUNE_",
        env_nested_delimiter="__",
        extra="ignore",
    )

    model: ModelConfig = Field(default_factory=ModelConfig)
    lora: LoRAConfig = Field(default_factory=LoRAConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    data: DataConfig = Field(
        default_factory=lambda: DataConfig(dataset_name="tatsu-lab/alpaca")
    )
    dpo: DPOConfig = Field(default_factory=DPOConfig)
    eval: EvalConfig = Field(default_factory=EvalConfig)
    wandb: WandbConfig = Field(default_factory=WandbConfig)
    distributed: DistributedConfig = Field(default_factory=DistributedConfig)

    @classmethod
    def from_yaml(cls, path: Union[str, Path]) -> "PipelineSettings":
        """Load settings from a YAML configuration file."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {path}")

        with open(path) as f:
            config_dict = yaml.safe_load(f)

        return cls(**config_dict)

    @classmethod
    def from_yaml_with_overrides(
        cls, path: Union[str, Path], overrides: Optional[Dict[str, Any]] = None
    ) -> "PipelineSettings":
        """Load settings from YAML and apply CLI/env overrides."""
        path = Path(path)
        with open(path) as f:
            config_dict = yaml.safe_load(f)

        if overrides:
            _deep_update(config_dict, overrides)

        return cls(**config_dict)

    def to_yaml(self, path: Union[str, Path]) -> None:
        """Export current settings to YAML."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            yaml.dump(
                self.model_dump(mode="json", exclude_none=True),
                f,
                default_flow_style=False,
                sort_keys=False,
            )

    @property
    def effective_batch_size(self) -> int:
        """Compute the effective batch size accounting for accumulation and GPUs."""
        return (
            self.training.per_device_train_batch_size
            * self.training.gradient_accumulation_steps
            * self.distributed.num_gpus
        )


def _deep_update(base: Dict, updates: Dict) -> Dict:
    """Recursively update a nested dictionary."""
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_update(base[key], value)
        else:
            base[key] = value
    return base


def load_config(
    config_path: Optional[str] = None,
    overrides: Optional[Dict[str, Any]] = None,
) -> PipelineSettings:
    """Primary config loading entry point.

    Priority: CLI overrides > env vars > YAML config > defaults.
    """
    if config_path:
        settings = PipelineSettings.from_yaml_with_overrides(config_path, overrides)
    else:
        settings = PipelineSettings()

    return settings
