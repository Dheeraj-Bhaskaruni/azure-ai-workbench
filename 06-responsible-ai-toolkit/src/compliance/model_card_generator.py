"""Model card generation following Mitchell et al. (2019) framework."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclass
class ModelDetails:
    """Model identification and overview."""

    name: str
    version: str = "1.0"
    type: str = ""
    architecture: str = ""
    owner: str = ""
    contact: str = ""
    date_created: str = ""
    license: str = ""
    description: str = ""
    citation: str = ""
    additional_info: dict[str, str] = field(default_factory=dict)


@dataclass
class IntendedUse:
    """Intended and out-of-scope uses."""

    primary_uses: list[str] = field(default_factory=list)
    primary_users: list[str] = field(default_factory=list)
    out_of_scope_uses: list[str] = field(default_factory=list)


@dataclass
class TrainingData:
    """Training data description."""

    datasets: list[str] = field(default_factory=list)
    preprocessing: str = ""
    size: str = ""
    distribution: str = ""
    known_limitations: list[str] = field(default_factory=list)


@dataclass
class EvaluationData:
    """Evaluation data and methodology."""

    datasets: list[str] = field(default_factory=list)
    motivation: str = ""
    preprocessing: str = ""


@dataclass
class PerformanceMetric:
    """A single performance metric."""

    name: str
    value: float
    unit: str = ""
    confidence_interval: str = ""
    conditions: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "value": round(self.value, 4),
            "unit": self.unit,
            "confidence_interval": self.confidence_interval,
            "conditions": self.conditions,
        }


@dataclass
class FairnessAnalysis:
    """Fairness analysis results."""

    metrics: dict[str, float] = field(default_factory=dict)
    groups_evaluated: list[str] = field(default_factory=list)
    known_biases: list[str] = field(default_factory=list)
    mitigation_strategies: list[str] = field(default_factory=list)


@dataclass
class ModelCard:
    """Complete model card following Mitchell et al. (2019)."""

    model_details: ModelDetails
    intended_use: IntendedUse = field(default_factory=IntendedUse)
    training_data: TrainingData = field(default_factory=TrainingData)
    evaluation_data: EvaluationData = field(default_factory=EvaluationData)
    performance_metrics: list[PerformanceMetric] = field(default_factory=list)
    fairness_analysis: FairnessAnalysis = field(default_factory=FairnessAnalysis)
    ethical_considerations: list[str] = field(default_factory=list)
    caveats_recommendations: list[str] = field(default_factory=list)
    quantitative_analyses: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_details": {
                "name": self.model_details.name,
                "version": self.model_details.version,
                "type": self.model_details.type,
                "architecture": self.model_details.architecture,
                "owner": self.model_details.owner,
                "license": self.model_details.license,
                "description": self.model_details.description,
            },
            "intended_use": {
                "primary_uses": self.intended_use.primary_uses,
                "primary_users": self.intended_use.primary_users,
                "out_of_scope_uses": self.intended_use.out_of_scope_uses,
            },
            "training_data": {
                "datasets": self.training_data.datasets,
                "size": self.training_data.size,
                "known_limitations": self.training_data.known_limitations,
            },
            "performance_metrics": [m.to_dict() for m in self.performance_metrics],
            "fairness_analysis": {
                "metrics": self.fairness_analysis.metrics,
                "groups_evaluated": self.fairness_analysis.groups_evaluated,
                "known_biases": self.fairness_analysis.known_biases,
                "mitigation_strategies": self.fairness_analysis.mitigation_strategies,
            },
            "ethical_considerations": self.ethical_considerations,
            "caveats_recommendations": self.caveats_recommendations,
        }


class ModelCardGenerator:
    """Generate model cards following the Mitchell et al. (2019) framework.

    Produces structured documentation for ML models covering details,
    intended use, training data, performance, fairness, and ethics.
    """

    def generate(self, card: ModelCard) -> str:
        """Generate a model card as Markdown text.

        Args:
            card: Populated ModelCard dataclass.

        Returns:
            Markdown-formatted model card string.
        """
        sections: list[str] = []

        # Header
        sections.append(f"# Model Card: {card.model_details.name}\n")
        sections.append(f"*Generated: {datetime.now(timezone.utc).isoformat()}*\n")

        # Model Details
        sections.append("## Model Details\n")
        d = card.model_details
        sections.append(f"- **Name:** {d.name}")
        sections.append(f"- **Version:** {d.version}")
        if d.type:
            sections.append(f"- **Type:** {d.type}")
        if d.architecture:
            sections.append(f"- **Architecture:** {d.architecture}")
        if d.owner:
            sections.append(f"- **Owner:** {d.owner}")
        if d.contact:
            sections.append(f"- **Contact:** {d.contact}")
        if d.license:
            sections.append(f"- **License:** {d.license}")
        if d.description:
            sections.append(f"\n{d.description}\n")

        # Intended Use
        sections.append("\n## Intended Use\n")
        if card.intended_use.primary_uses:
            sections.append("### Primary Intended Uses")
            for use in card.intended_use.primary_uses:
                sections.append(f"- {use}")
        if card.intended_use.primary_users:
            sections.append("\n### Primary Intended Users")
            for user in card.intended_use.primary_users:
                sections.append(f"- {user}")
        if card.intended_use.out_of_scope_uses:
            sections.append("\n### Out-of-Scope Uses")
            for use in card.intended_use.out_of_scope_uses:
                sections.append(f"- {use}")

        # Training Data
        sections.append("\n## Training Data\n")
        td = card.training_data
        if td.datasets:
            for ds in td.datasets:
                sections.append(f"- {ds}")
        if td.size:
            sections.append(f"\n**Size:** {td.size}")
        if td.preprocessing:
            sections.append(f"\n**Preprocessing:** {td.preprocessing}")
        if td.known_limitations:
            sections.append("\n### Known Limitations")
            for lim in td.known_limitations:
                sections.append(f"- {lim}")

        # Evaluation Data
        if card.evaluation_data.datasets:
            sections.append("\n## Evaluation Data\n")
            for ds in card.evaluation_data.datasets:
                sections.append(f"- {ds}")
            if card.evaluation_data.motivation:
                sections.append(f"\n**Motivation:** {card.evaluation_data.motivation}")

        # Performance Metrics
        if card.performance_metrics:
            sections.append("\n## Performance Metrics\n")
            sections.append("| Metric | Value | Conditions |")
            sections.append("|--------|-------|------------|")
            for m in card.performance_metrics:
                val = f"{m.value:.4f}" if isinstance(m.value, float) else str(m.value)
                sections.append(f"| {m.name} | {val} {m.unit} | {m.conditions} |")

        # Fairness Analysis
        sections.append("\n## Fairness Analysis\n")
        fa = card.fairness_analysis
        if fa.groups_evaluated:
            sections.append("**Groups Evaluated:** " + ", ".join(fa.groups_evaluated))
        if fa.metrics:
            sections.append("\n| Metric | Value |")
            sections.append("|--------|-------|")
            for name, value in fa.metrics.items():
                sections.append(f"| {name} | {value:.4f} |")
        if fa.known_biases:
            sections.append("\n### Known Biases")
            for bias in fa.known_biases:
                sections.append(f"- {bias}")
        if fa.mitigation_strategies:
            sections.append("\n### Mitigation Strategies")
            for strat in fa.mitigation_strategies:
                sections.append(f"- {strat}")

        # Ethical Considerations
        if card.ethical_considerations:
            sections.append("\n## Ethical Considerations\n")
            for item in card.ethical_considerations:
                sections.append(f"- {item}")

        # Caveats & Recommendations
        if card.caveats_recommendations:
            sections.append("\n## Caveats and Recommendations\n")
            for item in card.caveats_recommendations:
                sections.append(f"- {item}")

        return "\n".join(sections)

    def save(
        self,
        card: ModelCard,
        output_path: str | Path,
        format: str = "markdown",
    ) -> str:
        """Generate and save a model card.

        Args:
            card: Populated ModelCard.
            output_path: File path for the output.
            format: Output format ("markdown" or "json").

        Returns:
            The generated content string.
        """
        import json

        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        if format == "json":
            content = json.dumps(card.to_dict(), indent=2)
        else:
            content = self.generate(card)

        path.write_text(content, encoding="utf-8")
        return content
