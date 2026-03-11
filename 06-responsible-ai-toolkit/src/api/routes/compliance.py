"""Compliance API endpoints."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from src.api.schemas import (
    AuditRequest,
    AuditResponse,
    ModelCardRequest,
    ModelCardResponse,
    RiskAssessmentRequest,
    RiskAssessmentResponse,
)
from src.compliance.audit_generator import AuditGenerator, ComplianceFramework
from src.compliance.model_card_generator import (
    FairnessAnalysis,
    IntendedUse,
    ModelCard,
    ModelCardGenerator,
    ModelDetails,
    PerformanceMetric,
    TrainingData,
)
from src.compliance.risk_assessor import RiskAssessor

router = APIRouter(prefix="/compliance", tags=["compliance"])


@router.post("/audit", response_model=AuditResponse)
async def generate_audit(request: AuditRequest) -> AuditResponse:
    """Generate a compliance audit report."""
    try:
        framework_map = {
            "eu_ai_act": ComplianceFramework.EU_AI_ACT,
            "nist_ai_rmf": ComplianceFramework.NIST_AI_RMF,
            "ibm_ai_ethics": ComplianceFramework.IBM_AI_ETHICS,
        }
        framework = framework_map.get(request.framework)
        if not framework:
            raise HTTPException(
                status_code=400,
                detail=f"Unknown framework: {request.framework}. "
                f"Supported: {list(framework_map.keys())}",
            )

        generator = AuditGenerator(model_name=request.model_name)
        report = generator.generate_audit(framework, request.assessment_data)
        report_dict = report.to_dict()

        return AuditResponse(
            framework=report_dict["framework"],
            model_name=report_dict["model_name"],
            overall_status=report_dict["overall_status"],
            compliance_score=report_dict["compliance_score"],
            items=report_dict["items"],
            recommendations=report_dict["recommendations"],
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@router.post("/model-card", response_model=ModelCardResponse)
async def generate_model_card(request: ModelCardRequest) -> ModelCardResponse:
    """Generate a model card."""
    try:
        card = ModelCard(
            model_details=ModelDetails(
                name=request.name,
                version=request.version,
                description=request.description,
                architecture=request.architecture,
                owner=request.owner,
                license=request.license,
            ),
            intended_use=IntendedUse(
                primary_uses=request.intended_uses,
                out_of_scope_uses=request.out_of_scope_uses,
            ),
            training_data=TrainingData(datasets=request.training_datasets),
            performance_metrics=[
                PerformanceMetric(name=k, value=v)
                for k, v in request.performance_metrics.items()
            ],
            ethical_considerations=request.ethical_considerations,
        )

        generator = ModelCardGenerator()
        content = generator.generate(card)

        return ModelCardResponse(content=content, format="markdown")
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@router.post("/risk-assessment", response_model=RiskAssessmentResponse)
async def assess_risk(request: RiskAssessmentRequest) -> RiskAssessmentResponse:
    """Assess the risk level of an AI system."""
    try:
        assessor = RiskAssessor()
        report = assessor.assess(
            system_name=request.system_name,
            use_case=request.use_case,
            domain=request.domain,
        )
        report_dict = report.to_dict()

        return RiskAssessmentResponse(
            system_name=report_dict["system_name"],
            overall_risk_level=report_dict["overall_risk_level"],
            overall_risk_score=report_dict["overall_risk_score"],
            dimension_assessments=report_dict["dimension_assessments"],
            recommendations=report_dict["recommended_mitigations"],
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@router.get("/frameworks")
async def list_frameworks() -> dict:
    """List supported compliance frameworks."""
    return {
        "frameworks": [
            {
                "id": "eu_ai_act",
                "name": "EU AI Act",
                "description": "European Union Artificial Intelligence Act compliance.",
            },
            {
                "id": "nist_ai_rmf",
                "name": "NIST AI RMF",
                "description": "NIST AI Risk Management Framework.",
            },
            {
                "id": "ibm_ai_ethics",
                "name": "IBM AI Ethics",
                "description": "IBM Principles for Trust and Transparency.",
            },
        ]
    }
