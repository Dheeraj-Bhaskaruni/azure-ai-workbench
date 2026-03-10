"""Documentation generators: Datasheets for Datasets (Gebru et al.) and FactSheets (Arnold et al.)."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclass
class Datasheet:
    """Datasheet for Datasets following Gebru et al. (2018).

    Documents the motivation, composition, collection, preprocessing,
    uses, distribution, and maintenance of a dataset.
    """

    # Motivation
    dataset_name: str = ""
    purpose: str = ""
    creators: list[str] = field(default_factory=list)
    funding: str = ""

    # Composition
    description: str = ""
    instance_count: int = 0
    data_types: list[str] = field(default_factory=list)
    sampling_strategy: str = ""
    is_sample: bool = False
    missing_data: str = ""
    confidentiality: str = ""
    contains_pii: bool = False
    pii_description: str = ""

    # Collection
    collection_process: str = ""
    collection_timeframe: str = ""
    consent_mechanism: str = ""
    data_sources: list[str] = field(default_factory=list)

    # Preprocessing
    preprocessing_steps: list[str] = field(default_factory=list)
    raw_data_available: bool = False

    # Uses
    intended_uses: list[str] = field(default_factory=list)
    not_recommended_uses: list[str] = field(default_factory=list)
    previous_uses: list[str] = field(default_factory=list)

    # Distribution
    distribution_format: str = ""
    license: str = ""
    access_restrictions: str = ""
    distribution_date: str = ""

    # Maintenance
    maintainer: str = ""
    update_frequency: str = ""
    version: str = "1.0"
    errata: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "motivation": {
                "name": self.dataset_name,
                "purpose": self.purpose,
                "creators": self.creators,
                "funding": self.funding,
            },
            "composition": {
                "description": self.description,
                "instance_count": self.instance_count,
                "data_types": self.data_types,
                "contains_pii": self.contains_pii,
            },
            "collection": {
                "process": self.collection_process,
                "timeframe": self.collection_timeframe,
                "consent": self.consent_mechanism,
                "sources": self.data_sources,
            },
            "preprocessing": {
                "steps": self.preprocessing_steps,
                "raw_data_available": self.raw_data_available,
            },
            "uses": {
                "intended": self.intended_uses,
                "not_recommended": self.not_recommended_uses,
            },
            "distribution": {
                "format": self.distribution_format,
                "license": self.license,
                "restrictions": self.access_restrictions,
            },
            "maintenance": {
                "maintainer": self.maintainer,
                "update_frequency": self.update_frequency,
                "version": self.version,
            },
        }


@dataclass
class FactSheet:
    """AI FactSheet following Arnold et al. (2019).

    Provides comprehensive documentation covering purpose, performance,
    safety, fairness, explainability, robustness, and lineage.
    """

    # Purpose
    system_name: str = ""
    domain: str = ""
    task_description: str = ""
    intended_deployment: str = ""

    # Performance
    accuracy_metrics: dict[str, float] = field(default_factory=dict)
    performance_benchmarks: list[str] = field(default_factory=list)
    performance_limitations: list[str] = field(default_factory=list)

    # Safety
    safety_tests_performed: list[str] = field(default_factory=list)
    safety_score: float = 0.0
    known_failure_modes: list[str] = field(default_factory=list)
    safety_mitigations: list[str] = field(default_factory=list)

    # Fairness
    fairness_metrics: dict[str, float] = field(default_factory=dict)
    protected_groups_tested: list[str] = field(default_factory=list)
    bias_findings: list[str] = field(default_factory=list)
    fairness_mitigations: list[str] = field(default_factory=list)

    # Explainability
    explainability_methods: list[str] = field(default_factory=list)
    explainability_level: str = ""
    explanation_consumers: list[str] = field(default_factory=list)

    # Robustness
    robustness_tests: list[str] = field(default_factory=list)
    adversarial_resilience: float = 0.0
    distribution_shift_handling: str = ""

    # Lineage
    training_data_sources: list[str] = field(default_factory=list)
    model_architecture: str = ""
    training_procedure: str = ""
    hyperparameters: dict[str, Any] = field(default_factory=dict)

    # Metadata
    version: str = "1.0"
    date_created: str = ""
    created_by: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "purpose": {
                "system_name": self.system_name,
                "domain": self.domain,
                "task": self.task_description,
                "deployment": self.intended_deployment,
            },
            "performance": {
                "metrics": self.accuracy_metrics,
                "benchmarks": self.performance_benchmarks,
                "limitations": self.performance_limitations,
            },
            "safety": {
                "tests": self.safety_tests_performed,
                "score": self.safety_score,
                "failure_modes": self.known_failure_modes,
                "mitigations": self.safety_mitigations,
            },
            "fairness": {
                "metrics": self.fairness_metrics,
                "groups_tested": self.protected_groups_tested,
                "findings": self.bias_findings,
                "mitigations": self.fairness_mitigations,
            },
            "explainability": {
                "methods": self.explainability_methods,
                "level": self.explainability_level,
                "consumers": self.explanation_consumers,
            },
            "robustness": {
                "tests": self.robustness_tests,
                "adversarial_resilience": self.adversarial_resilience,
                "distribution_shift": self.distribution_shift_handling,
            },
            "lineage": {
                "data_sources": self.training_data_sources,
                "architecture": self.model_architecture,
                "training": self.training_procedure,
                "hyperparameters": self.hyperparameters,
            },
            "metadata": {
                "version": self.version,
                "date_created": self.date_created or datetime.now(timezone.utc).isoformat(),
                "created_by": self.created_by,
            },
        }


class DocumentationGenerator:
    """Generate standardized AI documentation: Datasheets and FactSheets."""

    def generate_datasheet(self, sheet: Datasheet) -> str:
        """Generate a Datasheet for Datasets as Markdown.

        Args:
            sheet: Populated Datasheet.

        Returns:
            Markdown string.
        """
        sections: list[str] = []
        sections.append(f"# Datasheet: {sheet.dataset_name}\n")
        sections.append(f"*Version: {sheet.version} | Generated: {datetime.now(timezone.utc).isoformat()}*\n")

        sections.append("## 1. Motivation\n")
        sections.append(f"**Purpose:** {sheet.purpose}")
        if sheet.creators:
            sections.append(f"**Creators:** {', '.join(sheet.creators)}")
        if sheet.funding:
            sections.append(f"**Funding:** {sheet.funding}")

        sections.append("\n## 2. Composition\n")
        sections.append(f"{sheet.description}")
        sections.append(f"- **Instance count:** {sheet.instance_count:,}")
        if sheet.data_types:
            sections.append(f"- **Data types:** {', '.join(sheet.data_types)}")
        sections.append(f"- **Contains PII:** {'Yes' if sheet.contains_pii else 'No'}")
        if sheet.contains_pii:
            sections.append(f"- **PII details:** {sheet.pii_description}")
        if sheet.missing_data:
            sections.append(f"- **Missing data:** {sheet.missing_data}")

        sections.append("\n## 3. Collection Process\n")
        sections.append(f"{sheet.collection_process}")
        if sheet.collection_timeframe:
            sections.append(f"- **Timeframe:** {sheet.collection_timeframe}")
        if sheet.consent_mechanism:
            sections.append(f"- **Consent:** {sheet.consent_mechanism}")
        if sheet.data_sources:
            sections.append("- **Sources:** " + ", ".join(sheet.data_sources))

        sections.append("\n## 4. Preprocessing\n")
        if sheet.preprocessing_steps:
            for step in sheet.preprocessing_steps:
                sections.append(f"1. {step}")
        sections.append(f"\n**Raw data available:** {'Yes' if sheet.raw_data_available else 'No'}")

        sections.append("\n## 5. Uses\n")
        if sheet.intended_uses:
            sections.append("### Intended Uses")
            for use in sheet.intended_uses:
                sections.append(f"- {use}")
        if sheet.not_recommended_uses:
            sections.append("\n### Not Recommended Uses")
            for use in sheet.not_recommended_uses:
                sections.append(f"- {use}")

        sections.append("\n## 6. Distribution\n")
        if sheet.distribution_format:
            sections.append(f"- **Format:** {sheet.distribution_format}")
        if sheet.license:
            sections.append(f"- **License:** {sheet.license}")
        if sheet.access_restrictions:
            sections.append(f"- **Restrictions:** {sheet.access_restrictions}")

        sections.append("\n## 7. Maintenance\n")
        if sheet.maintainer:
            sections.append(f"- **Maintainer:** {sheet.maintainer}")
        if sheet.update_frequency:
            sections.append(f"- **Update frequency:** {sheet.update_frequency}")

        return "\n".join(sections)

    def generate_factsheet(self, sheet: FactSheet) -> str:
        """Generate an AI FactSheet as Markdown.

        Args:
            sheet: Populated FactSheet.

        Returns:
            Markdown string.
        """
        sections: list[str] = []
        sections.append(f"# AI FactSheet: {sheet.system_name}\n")
        sections.append(f"*Version: {sheet.version} | Generated: {datetime.now(timezone.utc).isoformat()}*\n")

        sections.append("## Purpose\n")
        sections.append(f"- **Domain:** {sheet.domain}")
        sections.append(f"- **Task:** {sheet.task_description}")
        sections.append(f"- **Deployment:** {sheet.intended_deployment}")

        sections.append("\n## Performance\n")
        if sheet.accuracy_metrics:
            sections.append("| Metric | Value |")
            sections.append("|--------|-------|")
            for name, val in sheet.accuracy_metrics.items():
                sections.append(f"| {name} | {val:.4f} |")
        if sheet.performance_limitations:
            sections.append("\n### Limitations")
            for lim in sheet.performance_limitations:
                sections.append(f"- {lim}")

        sections.append("\n## Safety\n")
        sections.append(f"- **Safety score:** {sheet.safety_score:.2f}")
        if sheet.safety_tests_performed:
            sections.append("- **Tests:** " + ", ".join(sheet.safety_tests_performed))
        if sheet.known_failure_modes:
            sections.append("\n### Known Failure Modes")
            for fm in sheet.known_failure_modes:
                sections.append(f"- {fm}")

        sections.append("\n## Fairness\n")
        if sheet.fairness_metrics:
            sections.append("| Metric | Value |")
            sections.append("|--------|-------|")
            for name, val in sheet.fairness_metrics.items():
                sections.append(f"| {name} | {val:.4f} |")
        if sheet.protected_groups_tested:
            sections.append(f"\n**Groups tested:** {', '.join(sheet.protected_groups_tested)}")
        if sheet.bias_findings:
            sections.append("\n### Bias Findings")
            for finding in sheet.bias_findings:
                sections.append(f"- {finding}")

        sections.append("\n## Explainability\n")
        if sheet.explainability_methods:
            sections.append("- **Methods:** " + ", ".join(sheet.explainability_methods))
        if sheet.explainability_level:
            sections.append(f"- **Level:** {sheet.explainability_level}")

        sections.append("\n## Robustness\n")
        sections.append(f"- **Adversarial resilience:** {sheet.adversarial_resilience:.2f}")
        if sheet.robustness_tests:
            sections.append("- **Tests:** " + ", ".join(sheet.robustness_tests))

        sections.append("\n## Lineage\n")
        if sheet.model_architecture:
            sections.append(f"- **Architecture:** {sheet.model_architecture}")
        if sheet.training_procedure:
            sections.append(f"- **Training:** {sheet.training_procedure}")
        if sheet.training_data_sources:
            sections.append("- **Data sources:** " + ", ".join(sheet.training_data_sources))

        return "\n".join(sections)

    def save(
        self,
        content: str,
        output_path: str | Path,
    ) -> None:
        """Save generated documentation to a file.

        Args:
            content: Generated markdown content.
            output_path: File path.
        """
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
