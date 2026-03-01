"""Auto-generate model cards for fine-tuned models.

Creates standardized model cards with training configuration,
evaluation results, usage examples, and limitations.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.config.logging_config import get_logger
from src.config.settings import PipelineSettings

logger = get_logger(__name__)


@dataclass
class ModelCardData:
    """Data for generating a model card."""

    model_name: str = ""
    base_model: str = ""
    fine_tuning_strategy: str = ""
    dataset_name: str = ""
    dataset_size: int = 0
    training_config: Dict[str, Any] = field(default_factory=dict)
    eval_results: Dict[str, float] = field(default_factory=dict)
    benchmark_results: Dict[str, float] = field(default_factory=dict)
    safety_results: Dict[str, float] = field(default_factory=dict)
    training_time_hours: float = 0.0
    gpu_info: str = ""
    intended_use: str = ""
    limitations: List[str] = field(default_factory=list)
    tags: List[str] = field(default_factory=list)
    license: str = ""
    authors: List[str] = field(default_factory=list)


class ModelCardGenerator:
    """Generate comprehensive model cards from training metadata."""

    TEMPLATE = """---
{yaml_header}
---

# {model_name}

{description}

## Model Details

| Property | Value |
|----------|-------|
| **Base Model** | {base_model} |
| **Fine-tuning Strategy** | {strategy} |
| **Dataset** | {dataset_name} ({dataset_size:,} examples) |
| **Training Time** | {training_time:.1f} hours |
| **Hardware** | {gpu_info} |

## Training Configuration

{training_config_table}

## Evaluation Results

{eval_results_section}

{benchmark_section}

{safety_section}

## Usage

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained("{model_name}")
tokenizer = AutoTokenizer.from_pretrained("{model_name}")

prompt = "Your instruction here"
inputs = tokenizer(prompt, return_tensors="pt")
outputs = model.generate(**inputs, max_new_tokens=256)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```

## Intended Use

{intended_use}

## Limitations

{limitations_section}

## Training Data

This model was fine-tuned on **{dataset_name}** containing {dataset_size:,} examples.

## Citation

```bibtex
@misc{{{citation_key},
  title={{{model_name}}},
  author={{{authors}}},
  year={{{year}}},
  note={{Fine-tuned from {base_model}}}
}}
```

---
*Generated on {date}*
"""

    def __init__(self, settings: Optional[PipelineSettings] = None):
        self.settings = settings

    def generate(
        self,
        card_data: ModelCardData,
        output_path: Optional[str] = None,
    ) -> str:
        """Generate a model card from training metadata.

        Args:
            card_data: Model card data.
            output_path: Optional path to save the card.

        Returns:
            Model card as markdown string.
        """
        yaml_header = self._build_yaml_header(card_data)
        description = self._build_description(card_data)
        training_config_table = self._build_config_table(card_data.training_config)
        eval_results_section = self._build_eval_section(card_data.eval_results)
        benchmark_section = self._build_benchmark_section(card_data.benchmark_results)
        safety_section = self._build_safety_section(card_data.safety_results)
        limitations_section = self._build_limitations(card_data.limitations)

        card = self.TEMPLATE.format(
            yaml_header=yaml_header,
            model_name=card_data.model_name,
            description=description,
            base_model=card_data.base_model,
            strategy=card_data.fine_tuning_strategy,
            dataset_name=card_data.dataset_name,
            dataset_size=card_data.dataset_size,
            training_time=card_data.training_time_hours,
            gpu_info=card_data.gpu_info or "N/A",
            training_config_table=training_config_table,
            eval_results_section=eval_results_section,
            benchmark_section=benchmark_section,
            safety_section=safety_section,
            intended_use=card_data.intended_use or "General-purpose instruction following.",
            limitations_section=limitations_section,
            citation_key=card_data.model_name.replace("/", "_").replace("-", "_"),
            authors=", ".join(card_data.authors) if card_data.authors else "Unknown",
            year=datetime.now().year,
            date=datetime.now().strftime("%Y-%m-%d"),
        )

        if output_path:
            path = Path(output_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "w") as f:
                f.write(card)
            logger.info("model_card_saved", path=str(path))

        return card

    def generate_from_settings(
        self,
        settings: PipelineSettings,
        eval_results: Optional[Dict[str, float]] = None,
        benchmark_results: Optional[Dict[str, float]] = None,
        safety_results: Optional[Dict[str, float]] = None,
        training_time_hours: float = 0.0,
        output_path: Optional[str] = None,
    ) -> str:
        """Generate model card directly from PipelineSettings.

        Args:
            settings: Pipeline settings.
            eval_results: Evaluation metrics.
            benchmark_results: Benchmark scores.
            safety_results: Safety evaluation results.
            training_time_hours: Total training time.
            output_path: Optional save path.

        Returns:
            Model card markdown.
        """
        card_data = ModelCardData(
            model_name=f"{settings.model.name_or_path}-finetuned",
            base_model=settings.model.name_or_path,
            fine_tuning_strategy=settings.training.strategy.value,
            dataset_name=settings.data.dataset_name or settings.data.dataset_path or "custom",
            training_config={
                "learning_rate": settings.training.learning_rate,
                "epochs": settings.training.num_train_epochs,
                "batch_size": settings.effective_batch_size,
                "max_seq_length": settings.training.max_seq_length,
                "optimizer": settings.training.optim,
                "scheduler": settings.training.lr_scheduler_type,
                "precision": "bf16" if settings.training.bf16 else "fp16" if settings.training.fp16 else "fp32",
                "lora_r": settings.lora.r if settings.training.strategy.value in ("lora", "qlora") else "N/A",
                "lora_alpha": settings.lora.lora_alpha if settings.training.strategy.value in ("lora", "qlora") else "N/A",
            },
            eval_results=eval_results or {},
            benchmark_results=benchmark_results or {},
            safety_results=safety_results or {},
            training_time_hours=training_time_hours,
            tags=[
                settings.training.strategy.value,
                settings.model.name_or_path.split("/")[-1],
            ],
        )

        return self.generate(card_data, output_path)

    @staticmethod
    def _build_yaml_header(card_data: ModelCardData) -> str:
        lines = [
            f'language: "en"',
            f'license: "{card_data.license or "apache-2.0"}"',
            f'base_model: "{card_data.base_model}"',
        ]
        if card_data.tags:
            lines.append("tags:")
            for tag in card_data.tags:
                lines.append(f"  - {tag}")
        return "\n".join(lines)

    @staticmethod
    def _build_description(card_data: ModelCardData) -> str:
        return (
            f"This model is a fine-tuned version of **{card_data.base_model}** "
            f"using {card_data.fine_tuning_strategy} on the {card_data.dataset_name} dataset."
        )

    @staticmethod
    def _build_config_table(config: Dict[str, Any]) -> str:
        if not config:
            return "No configuration details available."
        lines = ["| Parameter | Value |", "|-----------|-------|"]
        for key, value in config.items():
            lines.append(f"| {key} | {value} |")
        return "\n".join(lines)

    @staticmethod
    def _build_eval_section(results: Dict[str, float]) -> str:
        if not results:
            return "### Evaluation Metrics\n\nNo evaluation metrics available."
        lines = ["### Evaluation Metrics\n", "| Metric | Score |", "|--------|-------|"]
        for metric, score in results.items():
            lines.append(f"| {metric} | {score:.4f} |")
        return "\n".join(lines)

    @staticmethod
    def _build_benchmark_section(results: Dict[str, float]) -> str:
        if not results:
            return ""
        lines = ["### Benchmark Results\n", "| Benchmark | Score |", "|-----------|-------|"]
        for name, score in results.items():
            lines.append(f"| {name} | {score:.4f} |")
        return "\n".join(lines)

    @staticmethod
    def _build_safety_section(results: Dict[str, float]) -> str:
        if not results:
            return ""
        lines = ["### Safety Evaluation\n", "| Metric | Score |", "|--------|-------|"]
        for name, score in results.items():
            lines.append(f"| {name} | {score:.4f} |")
        return "\n".join(lines)

    @staticmethod
    def _build_limitations(limitations: List[str]) -> str:
        if not limitations:
            limitations = [
                "May generate factually incorrect information.",
                "Should not be used for critical decision-making.",
                "May exhibit biases present in the training data.",
                "Not suitable for generating harmful or illegal content.",
            ]
        return "\n".join(f"- {lim}" for lim in limitations)
