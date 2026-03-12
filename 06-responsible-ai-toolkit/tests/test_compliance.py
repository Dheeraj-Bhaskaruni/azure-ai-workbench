"""Tests for the compliance module."""

from __future__ import annotations

import pytest

from src.compliance.audit_generator import (
    AuditGenerator,
    ComplianceFramework,
    ComplianceStatus,
)
from src.compliance.model_card_generator import (
    ModelCard,
    ModelCardGenerator,
    ModelDetails,
    IntendedUse,
    PerformanceMetric,
)
from src.compliance.risk_assessor import RiskAssessor, RiskLevel


class TestAuditGenerator:
    """Tests for the AuditGenerator."""

    def test_generate_eu_ai_act_audit(self):
        gen = AuditGenerator(model_name="test-model")
        report = gen.generate_audit(ComplianceFramework.EU_AI_ACT)
        assert report.framework == ComplianceFramework.EU_AI_ACT
        assert report.model_name == "test-model"
        assert len(report.items) > 0

    def test_generate_nist_audit(self):
        gen = AuditGenerator(model_name="test-model")
        report = gen.generate_audit(ComplianceFramework.NIST_AI_RMF)
        assert report.framework == ComplianceFramework.NIST_AI_RMF
        assert len(report.items) > 0

    def test_generate_ibm_audit(self):
        gen = AuditGenerator(model_name="test-model")
        report = gen.generate_audit(ComplianceFramework.IBM_AI_ETHICS)
        assert report.framework == ComplianceFramework.IBM_AI_ETHICS

    def test_audit_with_assessment_data(self):
        gen = AuditGenerator(model_name="test-model")
        data = {
            "EU-1": {"status": "compliant", "evidence": "Risk classified as limited."},
            "EU-2": {"status": "compliant", "evidence": "Transparency notice implemented."},
        }
        report = gen.generate_audit(ComplianceFramework.EU_AI_ACT, data)
        eu1 = next(i for i in report.items if i.id == "EU-1")
        assert eu1.status == ComplianceStatus.COMPLIANT

    def test_compliance_score(self):
        gen = AuditGenerator(model_name="test-model")
        data = {
            f"EU-{i}": {"status": "compliant", "evidence": "Done"}
            for i in range(1, 15)
        }
        report = gen.generate_audit(ComplianceFramework.EU_AI_ACT, data)
        assert report.compliance_score == pytest.approx(1.0)

    def test_generate_all_audits(self):
        gen = AuditGenerator(model_name="test-model")
        reports = gen.generate_all_audits()
        assert len(reports) == 3
        assert "eu_ai_act" in reports
        assert "nist_ai_rmf" in reports
        assert "ibm_ai_ethics" in reports


class TestModelCardGenerator:
    """Tests for the ModelCardGenerator."""

    def test_generate_basic_card(self):
        card = ModelCard(
            model_details=ModelDetails(
                name="TestModel",
                version="1.0",
                description="A test model.",
            )
        )
        gen = ModelCardGenerator()
        md = gen.generate(card)
        assert "TestModel" in md
        assert "1.0" in md

    def test_card_with_all_sections(self):
        card = ModelCard(
            model_details=ModelDetails(name="FullModel", version="2.0", owner="Team"),
            intended_use=IntendedUse(
                primary_uses=["Classification"],
                out_of_scope_uses=["Medical diagnosis"],
            ),
            performance_metrics=[
                PerformanceMetric(name="Accuracy", value=0.95),
                PerformanceMetric(name="F1", value=0.92),
            ],
            ethical_considerations=["May exhibit gender bias."],
        )
        gen = ModelCardGenerator()
        md = gen.generate(card)
        assert "FullModel" in md
        assert "Classification" in md
        assert "Medical diagnosis" in md
        assert "0.9500" in md
        assert "gender bias" in md

    def test_to_dict(self):
        card = ModelCard(model_details=ModelDetails(name="Test"))
        d = card.to_dict()
        assert d["model_details"]["name"] == "Test"


class TestRiskAssessor:
    """Tests for the RiskAssessor."""

    def test_minimal_risk(self):
        assessor = RiskAssessor()
        report = assessor.assess(
            system_name="Simple Bot",
            use_case="Weather information",
            domain="entertainment",
        )
        assert report.overall_risk_level in (RiskLevel.MINIMAL, RiskLevel.LIMITED)

    def test_high_risk_domain(self):
        assessor = RiskAssessor()
        report = assessor.assess(
            system_name="Medical AI",
            use_case="Diagnosis assistance",
            domain="healthcare",
        )
        assert report.overall_risk_level == RiskLevel.HIGH

    def test_unacceptable_use_case(self):
        assessor = RiskAssessor()
        report = assessor.assess(
            system_name="Scoring System",
            use_case="social_scoring",
            domain="government",
        )
        assert report.overall_risk_level == RiskLevel.UNACCEPTABLE

    def test_report_has_dimensions(self):
        assessor = RiskAssessor()
        report = assessor.assess("Test System", "General Q&A")
        assert len(report.dimension_assessments) > 0

    def test_to_dict(self):
        assessor = RiskAssessor()
        report = assessor.assess("Test", "Testing")
        d = report.to_dict()
        assert "overall_risk_level" in d
        assert "dimension_assessments" in d
