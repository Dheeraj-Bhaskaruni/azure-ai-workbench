"""Risk level assessment for AI systems based on use case and characteristics."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from src.config.logging_config import get_logger

logger = get_logger(__name__)


class RiskLevel(str, Enum):
    UNACCEPTABLE = "unacceptable"
    HIGH = "high"
    LIMITED = "limited"
    MINIMAL = "minimal"


class RiskDimension(str, Enum):
    SAFETY = "safety"
    FAIRNESS = "fairness"
    PRIVACY = "privacy"
    TRANSPARENCY = "transparency"
    ROBUSTNESS = "robustness"
    ACCOUNTABILITY = "accountability"
    HUMAN_AUTONOMY = "human_autonomy"
    SOCIETAL_IMPACT = "societal_impact"


@dataclass
class DimensionAssessment:
    """Assessment for a single risk dimension."""

    dimension: RiskDimension
    risk_level: RiskLevel
    score: float  # 0-1, higher = more risky
    factors: list[str] = field(default_factory=list)
    mitigations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "dimension": self.dimension.value,
            "risk_level": self.risk_level.value,
            "score": round(self.score, 4),
            "factors": self.factors,
            "mitigations": self.mitigations,
        }


@dataclass
class RiskAssessmentReport:
    """Complete risk assessment report."""

    system_name: str
    use_case: str
    overall_risk_level: RiskLevel = RiskLevel.MINIMAL
    overall_risk_score: float = 0.0
    dimension_assessments: list[DimensionAssessment] = field(default_factory=list)
    high_risk_factors: list[str] = field(default_factory=list)
    recommended_mitigations: list[str] = field(default_factory=list)
    classification_rationale: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "system_name": self.system_name,
            "use_case": self.use_case,
            "overall_risk_level": self.overall_risk_level.value,
            "overall_risk_score": round(self.overall_risk_score, 4),
            "dimension_assessments": [d.to_dict() for d in self.dimension_assessments],
            "high_risk_factors": self.high_risk_factors,
            "recommended_mitigations": self.recommended_mitigations,
            "classification_rationale": self.classification_rationale,
        }


# Domains that are automatically high-risk under EU AI Act
HIGH_RISK_DOMAINS = {
    "biometric_identification",
    "critical_infrastructure",
    "education",
    "employment",
    "essential_services",
    "law_enforcement",
    "migration_asylum",
    "justice_democratic",
    "healthcare",
    "financial_services",
}

# Use cases that are considered unacceptable
UNACCEPTABLE_USE_CASES = {
    "social_scoring",
    "mass_surveillance",
    "subliminal_manipulation",
    "exploitation_vulnerabilities",
    "real_time_biometric_public",
}

# Risk factor catalog
RISK_FACTORS: dict[RiskDimension, list[tuple[str, float, str]]] = {
    RiskDimension.SAFETY: [
        ("autonomous_decisions", 0.8, "System makes autonomous decisions affecting safety."),
        ("physical_interaction", 0.7, "System interacts with the physical world."),
        ("healthcare_context", 0.9, "System used in healthcare decision-making."),
        ("high_stakes_decisions", 0.8, "Decisions have significant consequences for individuals."),
    ],
    RiskDimension.FAIRNESS: [
        ("demographic_decisions", 0.8, "System makes decisions based on demographic data."),
        ("hiring_screening", 0.9, "System used for hiring or screening."),
        ("credit_scoring", 0.8, "System used for credit or lending decisions."),
        ("limited_training_diversity", 0.6, "Training data has limited demographic diversity."),
    ],
    RiskDimension.PRIVACY: [
        ("personal_data_processing", 0.7, "System processes personal data."),
        ("biometric_data", 0.9, "System processes biometric data."),
        ("health_data", 0.9, "System processes health-related data."),
        ("data_retention", 0.5, "System retains user data over time."),
    ],
    RiskDimension.TRANSPARENCY: [
        ("black_box_model", 0.7, "Model is not interpretable (black box)."),
        ("no_user_notification", 0.8, "Users are not informed about AI involvement."),
        ("complex_decision_logic", 0.5, "Decision logic is complex and hard to explain."),
    ],
    RiskDimension.ROBUSTNESS: [
        ("adversarial_exposure", 0.7, "System is exposed to adversarial inputs."),
        ("distribution_shift", 0.6, "Deployment environment differs from training."),
        ("single_point_failure", 0.8, "System is a single point of failure."),
    ],
    RiskDimension.ACCOUNTABILITY: [
        ("no_human_oversight", 0.8, "No human oversight mechanism exists."),
        ("no_audit_trail", 0.7, "No audit trail for decisions."),
        ("unclear_liability", 0.6, "Liability for harm is unclear."),
    ],
    RiskDimension.HUMAN_AUTONOMY: [
        ("overrides_human_decision", 0.9, "System can override human decisions."),
        ("addictive_design", 0.7, "System uses engagement-maximizing techniques."),
        ("emotional_manipulation", 0.8, "System may manipulate user emotions."),
    ],
    RiskDimension.SOCIETAL_IMPACT: [
        ("large_scale_deployment", 0.6, "System deployed at large scale."),
        ("public_discourse", 0.7, "System influences public discourse."),
        ("environmental_impact", 0.4, "System has significant environmental footprint."),
    ],
}


class RiskAssessor:
    """Assess the risk level of AI systems based on use case and characteristics.

    Uses a multi-dimensional scoring approach considering safety, fairness,
    privacy, transparency, robustness, accountability, human autonomy, and
    societal impact.
    """

    def assess(
        self,
        system_name: str,
        use_case: str,
        domain: str = "",
        applicable_factors: dict[str, list[str]] | None = None,
        custom_scores: dict[str, float] | None = None,
    ) -> RiskAssessmentReport:
        """Perform a risk assessment for an AI system.

        Args:
            system_name: Name of the AI system.
            use_case: Description of the use case.
            domain: Domain (e.g., 'healthcare', 'finance'). Used for auto-classification.
            applicable_factors: Mapping of dimension name to list of applicable factor IDs.
            custom_scores: Override scores for specific dimensions.

        Returns:
            RiskAssessmentReport.
        """
        report = RiskAssessmentReport(system_name=system_name, use_case=use_case)

        # Check for unacceptable use cases
        use_case_lower = use_case.lower().replace(" ", "_")
        if use_case_lower in UNACCEPTABLE_USE_CASES:
            report.overall_risk_level = RiskLevel.UNACCEPTABLE
            report.overall_risk_score = 1.0
            report.classification_rationale = (
                f"Use case '{use_case}' is classified as unacceptable risk."
            )
            return report

        # Check for high-risk domain
        is_high_risk_domain = domain.lower().replace(" ", "_") in HIGH_RISK_DOMAINS

        # Assess each dimension
        dimension_scores: list[float] = []

        for dimension in RiskDimension:
            factors = RISK_FACTORS.get(dimension, [])
            applicable = applicable_factors.get(dimension.value, []) if applicable_factors else []

            dim_score = 0.0
            active_factors: list[str] = []
            mitigations: list[str] = []

            for factor_id, factor_score, factor_desc in factors:
                if not applicable or factor_id in applicable:
                    # If no specific factors provided, use all with half weight
                    weight = 1.0 if applicable else 0.3
                    dim_score += factor_score * weight
                    active_factors.append(factor_desc)

            # Normalize to [0, 1]
            max_possible = sum(f[1] for f in factors) if factors else 1.0
            dim_score = min(1.0, dim_score / max_possible) if max_possible > 0 else 0.0

            # Apply custom score override
            if custom_scores and dimension.value in custom_scores:
                dim_score = custom_scores[dimension.value]

            # Determine dimension risk level
            if dim_score >= 0.75:
                dim_risk = RiskLevel.HIGH
                mitigations.append(f"Implement strong controls for {dimension.value}.")
            elif dim_score >= 0.5:
                dim_risk = RiskLevel.LIMITED
                mitigations.append(f"Monitor and mitigate {dimension.value} risks.")
            else:
                dim_risk = RiskLevel.MINIMAL

            assessment = DimensionAssessment(
                dimension=dimension,
                risk_level=dim_risk,
                score=dim_score,
                factors=active_factors,
                mitigations=mitigations,
            )
            report.dimension_assessments.append(assessment)
            dimension_scores.append(dim_score)

            if dim_risk == RiskLevel.HIGH:
                report.high_risk_factors.extend(active_factors)

        # Compute overall risk
        report.overall_risk_score = float(max(dimension_scores)) if dimension_scores else 0.0

        # Classification
        if is_high_risk_domain or report.overall_risk_score >= 0.75:
            report.overall_risk_level = RiskLevel.HIGH
        elif report.overall_risk_score >= 0.5:
            report.overall_risk_level = RiskLevel.LIMITED
        else:
            report.overall_risk_level = RiskLevel.MINIMAL

        # Rationale
        rationale_parts = []
        if is_high_risk_domain:
            rationale_parts.append(f"Domain '{domain}' is classified as high-risk.")
        rationale_parts.append(
            f"Maximum dimension risk score: {report.overall_risk_score:.2f}."
        )
        high_dims = [
            a.dimension.value
            for a in report.dimension_assessments
            if a.risk_level == RiskLevel.HIGH
        ]
        if high_dims:
            rationale_parts.append(
                f"High-risk dimensions: {', '.join(high_dims)}."
            )
        report.classification_rationale = " ".join(rationale_parts)

        # Collect mitigations
        for assessment in report.dimension_assessments:
            report.recommended_mitigations.extend(assessment.mitigations)

        logger.info(
            "risk_assessment_complete",
            system=system_name,
            risk_level=report.overall_risk_level.value,
            score=report.overall_risk_score,
        )
        return report
