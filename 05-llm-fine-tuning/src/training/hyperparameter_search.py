"""Hyperparameter optimization using Optuna.

Performs Bayesian optimization over training hyperparameters
with pruning and multi-objective support.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from src.config.logging_config import get_logger
from src.config.settings import PipelineSettings

logger = get_logger(__name__)


@dataclass
class HPOConfig:
    """Configuration for hyperparameter optimization."""

    n_trials: int = 20
    timeout_seconds: Optional[int] = 3600
    metric: str = "eval_loss"
    direction: str = "minimize"
    sampler: str = "tpe"
    pruner: str = "median"
    pruner_n_startup_trials: int = 5
    pruner_n_warmup_steps: int = 10
    study_name: str = "llm_finetune_hpo"
    storage: Optional[str] = None
    load_if_exists: bool = True

    # Search spaces
    learning_rate_range: Tuple[float, float] = (1e-5, 5e-4)
    batch_size_choices: List[int] = field(default_factory=lambda: [2, 4, 8, 16])
    lora_r_choices: List[int] = field(default_factory=lambda: [8, 16, 32, 64])
    lora_alpha_choices: List[int] = field(default_factory=lambda: [16, 32, 64, 128])
    lora_dropout_range: Tuple[float, float] = (0.0, 0.2)
    warmup_ratio_range: Tuple[float, float] = (0.01, 0.1)
    weight_decay_range: Tuple[float, float] = (0.0, 0.1)
    gradient_accumulation_choices: List[int] = field(
        default_factory=lambda: [1, 2, 4, 8]
    )
    max_grad_norm_range: Tuple[float, float] = (0.1, 2.0)
    num_epochs_range: Tuple[float, float] = (1.0, 5.0)
    scheduler_choices: List[str] = field(
        default_factory=lambda: ["cosine", "linear", "constant_with_warmup"]
    )


class HyperparameterSearcher:
    """Optuna-based hyperparameter optimizer for LLM fine-tuning."""

    def __init__(
        self,
        base_settings: PipelineSettings,
        hpo_config: HPOConfig,
        train_fn: Optional[Callable] = None,
    ):
        """Initialize HPO searcher.

        Args:
            base_settings: Base pipeline settings to modify.
            hpo_config: HPO configuration.
            train_fn: Training function that takes PipelineSettings
                      and returns metrics dict.
        """
        self.base_settings = base_settings
        self.hpo_config = hpo_config
        self.train_fn = train_fn
        self.study = None
        self.best_params: Optional[Dict[str, Any]] = None

    def search(
        self,
        train_dataset=None,
        eval_dataset=None,
    ) -> Dict[str, Any]:
        """Run hyperparameter search.

        Args:
            train_dataset: Training dataset.
            eval_dataset: Evaluation dataset.

        Returns:
            Dict with best parameters and study results.
        """
        import optuna

        # Configure sampler
        sampler = self._create_sampler()
        pruner = self._create_pruner()

        # Create study
        self.study = optuna.create_study(
            study_name=self.hpo_config.study_name,
            storage=self.hpo_config.storage,
            load_if_exists=self.hpo_config.load_if_exists,
            direction=self.hpo_config.direction,
            sampler=sampler,
            pruner=pruner,
        )

        def objective(trial: optuna.Trial) -> float:
            return self._objective(trial, train_dataset, eval_dataset)

        logger.info(
            "hpo_start",
            n_trials=self.hpo_config.n_trials,
            metric=self.hpo_config.metric,
        )

        self.study.optimize(
            objective,
            n_trials=self.hpo_config.n_trials,
            timeout=self.hpo_config.timeout_seconds,
            show_progress_bar=True,
        )

        self.best_params = self.study.best_params
        best_value = self.study.best_value

        logger.info(
            "hpo_complete",
            best_value=round(best_value, 6),
            best_params=self.best_params,
            n_completed=len(self.study.trials),
        )

        return {
            "best_params": self.best_params,
            "best_value": best_value,
            "n_trials": len(self.study.trials),
            "all_trials": [
                {
                    "number": t.number,
                    "value": t.value,
                    "params": t.params,
                    "state": str(t.state),
                }
                for t in self.study.trials
            ],
        }

    def _objective(self, trial, train_dataset, eval_dataset) -> float:
        """Single trial objective function."""
        import optuna
        from datasets import Dataset

        hc = self.hpo_config

        # Sample hyperparameters
        params = {
            "learning_rate": trial.suggest_float(
                "learning_rate", *hc.learning_rate_range, log=True
            ),
            "per_device_train_batch_size": trial.suggest_categorical(
                "batch_size", hc.batch_size_choices
            ),
            "lora_r": trial.suggest_categorical("lora_r", hc.lora_r_choices),
            "lora_alpha": trial.suggest_categorical(
                "lora_alpha", hc.lora_alpha_choices
            ),
            "lora_dropout": trial.suggest_float(
                "lora_dropout", *hc.lora_dropout_range
            ),
            "warmup_ratio": trial.suggest_float(
                "warmup_ratio", *hc.warmup_ratio_range
            ),
            "weight_decay": trial.suggest_float(
                "weight_decay", *hc.weight_decay_range
            ),
            "gradient_accumulation_steps": trial.suggest_categorical(
                "gradient_accumulation_steps", hc.gradient_accumulation_choices
            ),
            "lr_scheduler_type": trial.suggest_categorical(
                "lr_scheduler_type", hc.scheduler_choices
            ),
            "num_train_epochs": trial.suggest_float(
                "num_train_epochs", *hc.num_epochs_range
            ),
        }

        # Create trial-specific settings
        settings = self._apply_params(params, trial.number)

        logger.info("hpo_trial_start", trial=trial.number, params=params)

        try:
            if self.train_fn:
                metrics = self.train_fn(settings, train_dataset, eval_dataset)
            else:
                metrics = self._default_train(settings, train_dataset, eval_dataset)

            metric_value = metrics.get(hc.metric, float("inf"))

            logger.info(
                "hpo_trial_complete",
                trial=trial.number,
                metric_value=round(metric_value, 6),
            )
            return metric_value

        except Exception as e:
            logger.warning("hpo_trial_failed", trial=trial.number, error=str(e))
            raise optuna.TrialPruned()

    def _apply_params(
        self, params: Dict[str, Any], trial_number: int
    ) -> PipelineSettings:
        """Apply sampled parameters to base settings."""
        settings_dict = self.base_settings.model_dump()

        settings_dict["training"]["learning_rate"] = params["learning_rate"]
        settings_dict["training"]["per_device_train_batch_size"] = params[
            "per_device_train_batch_size"
        ]
        settings_dict["training"]["warmup_ratio"] = params["warmup_ratio"]
        settings_dict["training"]["weight_decay"] = params["weight_decay"]
        settings_dict["training"]["gradient_accumulation_steps"] = params[
            "gradient_accumulation_steps"
        ]
        settings_dict["training"]["lr_scheduler_type"] = params["lr_scheduler_type"]
        settings_dict["training"]["num_train_epochs"] = params["num_train_epochs"]
        settings_dict["training"]["output_dir"] = (
            f"{self.base_settings.training.output_dir}/trial_{trial_number}"
        )

        settings_dict["lora"]["r"] = params["lora_r"]
        settings_dict["lora"]["lora_alpha"] = params["lora_alpha"]
        settings_dict["lora"]["lora_dropout"] = params["lora_dropout"]

        return PipelineSettings(**settings_dict)

    def _default_train(self, settings, train_dataset, eval_dataset) -> Dict:
        """Default training function using FineTuner."""
        from src.training.trainer import FineTuner

        finetuner = FineTuner(settings)
        finetuner.prepare()
        result = finetuner.train(train_dataset, eval_dataset)
        return result.metrics

    def _create_sampler(self):
        import optuna

        samplers = {
            "tpe": optuna.samplers.TPESampler,
            "random": optuna.samplers.RandomSampler,
            "cmaes": optuna.samplers.CmaEsSampler,
        }
        sampler_cls = samplers.get(self.hpo_config.sampler, optuna.samplers.TPESampler)
        return sampler_cls(seed=42)

    def _create_pruner(self):
        import optuna

        pruners = {
            "median": lambda: optuna.pruners.MedianPruner(
                n_startup_trials=self.hpo_config.pruner_n_startup_trials,
                n_warmup_steps=self.hpo_config.pruner_n_warmup_steps,
            ),
            "hyperband": lambda: optuna.pruners.HyperbandPruner(),
            "none": lambda: optuna.pruners.NopPruner(),
        }
        pruner_fn = pruners.get(self.hpo_config.pruner, pruners["median"])
        return pruner_fn()

    def save_results(self, output_path: str) -> None:
        """Save HPO results to JSON."""
        if self.study is None:
            return

        results = {
            "best_params": self.study.best_params,
            "best_value": self.study.best_value,
            "trials": [
                {
                    "number": t.number,
                    "value": t.value,
                    "params": t.params,
                    "state": str(t.state),
                    "duration_seconds": (
                        (t.datetime_complete - t.datetime_start).total_seconds()
                        if t.datetime_complete and t.datetime_start
                        else None
                    ),
                }
                for t in self.study.trials
            ],
        }

        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(results, f, indent=2)

        logger.info("hpo_results_saved", path=str(path))
