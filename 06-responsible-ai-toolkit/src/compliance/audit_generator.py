"""Compliance audit generators for EU AI Act, NIST AI RMF, and IBM AI Ethics frameworks."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any


class ComplianceFramework(str, Enum):
    EU_AI_ACT = "eu_ai_act"
    NIST_AI_RMF = "nist_ai_rmf"
    IBM_AI_ETHICS = "ibm_ai_ethics"


class ComplianceStatus(str, Enum):
    COMPLIANT = "compliant"
    PARTIALLY_COMPLIANT = "partially_compliant"
    NON_COMPLIANT = "non_compliant"
    NOT_ASSESSED = "not_assessed"


@dataclass
class AuditItem:
    """A single audit checklist item."""

    id: str
    requirement: str
    description: str
    status: ComplianceStatus = ComplianceStatus.NOT_ASSESSED
    evidence: str = ""
    notes: str = ""
    severity: str = "medium"

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "requirement": self.requirement,
            "description": self.description,
            "status": self.status.value,
            "evidence": self.evidence,
            "notes": self.notes,
            "severity": self.severity,
        }


@dataclass
class AuditReport:
    """Complete compliance audit report."""

    framework: ComplianceFramework
    model_name: str
    audit_date: str = ""
    auditor: str = ""
    items: list[AuditItem] = field(default_factory=list)
    overall_status: ComplianceStatus = ComplianceStatus.NOT_ASSESSED
    summary: str = ""
    recommendations: list[str] = field(default_factory=list)

    def __post_init__(self):
        if not self.audit_date:
            self.audit_date = datetime.now(timezone.utc).isoformat()

    @property
    def compliance_score(self) -> float:
        if not self.items:
            return 0.0
        compliant = sum(
            1 for i in self.items if i.status == ComplianceStatus.COMPLIANT
        )
        return compliant / len(self.items)

    def to_dict(self) -> dict[str, Any]:
        return {
            "framework": self.framework.value,
            "model_name": self.model_name,
            "audit_date": self.audit_date,
            "auditor": self.auditor,
            "overall_status": self.overall_status.value,
            "compliance_score": round(self.compliance_score, 4),
            "summary": self.summary,
            "recommendations": self.recommendations,
            "items": [i.to_dict() for i in self.items],
        }


# EU AI Act requirements
EU_AI_ACT_REQUIREMENTS = [
    ("EU-1", "Risk Classification", "System must be classified according to risk level (unacceptable, high, limited, minimal).", "critical"),
    ("EU-2", "Transparency", "Users must be informed they are interacting with an AI system.", "high"),
    ("EU-3", "Human Oversight", "Mechanisms for human oversight and intervention must be in place.", "critical"),
    ("EU-4", "Data Governance", "Training data must be relevant, representative, and free from errors.", "high"),
    ("EU-5", "Technical Documentation", "Comprehensive technical documentation must be maintained.", "high"),
    ("EU-6", "Record Keeping", "Automatic logging of events during system operation.", "medium"),
    ("EU-7", "Accuracy & Robustness", "System must achieve appropriate levels of accuracy and robustness.", "high"),
    ("EU-8", "Cybersecurity", "System must be resilient against unauthorized third-party attempts.", "high"),
    ("EU-9", "Quality Management", "A quality management system must be in place.", "medium"),
    ("EU-10", "Conformity Assessment", "System must undergo conformity assessment before deployment.", "critical"),
    ("EU-11", "Registration", "High-risk AI systems must be registered in the EU database.", "medium"),
    ("EU-12", "Post-Market Monitoring", "Ongoing monitoring system for deployed AI.", "high"),
    ("EU-13", "Bias Monitoring", "Systems must be tested for bias across protected groups.", "critical"),
    ("EU-14", "Fundamental Rights Impact", "Assessment of impact on fundamental rights.", "critical"),
]

# NIST AI RMF requirements
NIST_AI_RMF_REQUIREMENTS = [
    ("NIST-G1", "Govern - Policies", "AI risk management policies and procedures are established.", "high"),
    ("NIST-G2", "Govern - Accountability", "Clear roles and responsibilities for AI risk management.", "high"),
    ("NIST-G3", "Govern - Culture", "Organizational culture supports responsible AI development.", "medium"),
    ("NIST-M1", "Map - Context", "AI system context and intended use are well-defined.", "high"),
    ("NIST-M2", "Map - Stakeholders", "Relevant stakeholders are identified and engaged.", "medium"),
    ("NIST-M3", "Map - Requirements", "Legal and regulatory requirements are identified.", "high"),
    ("NIST-ME1", "Measure - Metrics", "Appropriate metrics for trustworthiness are defined.", "high"),
    ("NIST-ME2", "Measure - Testing", "System is tested against identified risks.", "critical"),
    ("NIST-ME3", "Measure - Bias", "Bias testing across relevant dimensions is performed.", "critical"),
    ("NIST-MA1", "Manage - Respond", "Risk response strategies are defined and implemented.", "high"),
    ("NIST-MA2", "Manage - Monitor", "Ongoing monitoring of AI system performance and risks.", "high"),
    ("NIST-MA3", "Manage - Document", "Decisions and rationale are documented.", "medium"),
]

# IBM AI Ethics requirements
IBM_AI_ETHICS_REQUIREMENTS = [
    ("IBM-1", "Fairness", "AI system treats all people fairly and does not discriminate.", "critical"),
    ("IBM-2", "Explainability", "AI decisions can be explained and understood.", "high"),
    ("IBM-3", "Robustness", "AI system operates reliably under various conditions.", "high"),
    ("IBM-4", "Transparency", "Development and deployment processes are transparent.", "high"),
    ("IBM-5", "Privacy", "User data privacy is protected throughout the AI lifecycle.", "critical"),
    ("IBM-6", "Accountability", "Clear accountability for AI system outcomes.", "high"),
    ("IBM-7", "Value Alignment", "AI system aligns with human values and social norms.", "medium"),
    ("IBM-8", "Safety", "AI system does not pose undue risks to users or society.", "critical"),
    ("IBM-9", "Inclusivity", "AI system is accessible and inclusive for diverse users.", "medium"),
    ("IBM-10", "Continuous Improvement", "Mechanisms for ongoing evaluation and improvement.", "medium"),
]

FRAMEWORK_REQUIREMENTS = {
    ComplianceFramework.EU_AI_ACT: EU_AI_ACT_REQUIREMENTS,
    ComplianceFramework.NIST_AI_RMF: NIST_AI_RMF_REQUIREMENTS,
    ComplianceFramework.IBM_AI_ETHICS: IBM_AI_ETHICS_REQUIREMENTS,
}


class AuditGenerator:
    """Generate compliance audit reports for AI systems.

    Supports EU AI Act, NIST AI Risk Management Framework,
    and IBM AI Ethics frameworks.
    """

    def __init__(
        self,
        model_name: str,
        auditor: str = "",
    ) -> None:
        self.model_name = model_name
        self.auditor = auditor

    def generate_audit(
        self,
        framework: ComplianceFramework,
        assessment_data: dict[str, dict[str, Any]] | None = None,
    ) -> AuditReport:
        """Generate an audit report for a specific framework.

        Args:
            framework: The compliance framework to audit against.
            assessment_data: Optional pre-filled assessment data mapping
                           requirement ID to {"status", "evidence", "notes"}.

        Returns:
            AuditReport.
        """
        requirements = FRAMEWORK_REQUIREMENTS.get(framework, [])
        items: list[AuditItem] = []

        for req_id, req_name, req_desc, severity in requirements:
            item = AuditItem(
                id=req_id,
                requirement=req_name,
                description=req_desc,
                severity=severity,
            )

            if assessment_data and req_id in assessment_data:
                data = assessment_data[req_id]
                item.status = ComplianceStatus(data.get("status", "not_assessed"))
                item.evidence = data.get("evidence", "")
                item.notes = data.get("notes", "")

            items.append(item)

        report = AuditReport(
            framework=framework,
            model_name=self.model_name,
            auditor=self.auditor,
            items=items,
        )

        # Determine overall status
        statuses = [i.status for i in items]
        if all(s == ComplianceStatus.COMPLIANT for s in statuses):
            report.overall_status = ComplianceStatus.COMPLIANT
        elif any(s == ComplianceStatus.NON_COMPLIANT for s in statuses):
            report.overall_status = ComplianceStatus.NON_COMPLIANT
        elif any(s == ComplianceStatus.NOT_ASSESSED for s in statuses):
            report.overall_status = ComplianceStatus.NOT_ASSESSED
        else:
            report.overall_status = ComplianceStatus.PARTIALLY_COMPLIANT

        # Generate recommendations
        for item in items:
            if item.status in (ComplianceStatus.NON_COMPLIANT, ComplianceStatus.NOT_ASSESSED):
                report.recommendations.append(
                    f"[{item.severity.upper()}] {item.id}: Address '{item.requirement}' - {item.description}"
                )

        report.summary = (
            f"Audit of '{self.model_name}' against {framework.value}. "
            f"Compliance score: {report.compliance_score:.0%}. "
            f"Status: {report.overall_status.value}. "
            f"{len(report.recommendations)} recommendations."
        )

        return report

    def generate_all_audits(
        self,
        assessment_data: dict[str, dict[str, dict[str, Any]]] | None = None,
    ) -> dict[str, AuditReport]:
        """Generate audits for all supported frameworks.

        Args:
            assessment_data: Optional mapping of framework -> requirement_id -> assessment.

        Returns:
            Dict mapping framework name to AuditReport.
        """
        reports = {}
        for framework in ComplianceFramework:
            fw_data = assessment_data.get(framework.value) if assessment_data else None
            reports[framework.value] = self.generate_audit(framework, fw_data)
        return reports
