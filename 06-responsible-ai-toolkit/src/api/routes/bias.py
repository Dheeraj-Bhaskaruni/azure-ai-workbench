"""Bias analysis API endpoints."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from src.api.schemas import (
    BiasAugmentRequest,
    DemographicAnalysisRequest,
    DemographicAnalysisResponse,
    FairnessRequest,
    FairnessResponse,
)
from src.bias.demographic_analyzer import DemographicAnalyzer
from src.bias.fairness_metrics import compute_all_metrics
from src.bias.mitigation import CounterfactualAugmenter

router = APIRouter(prefix="/bias", tags=["bias"])


@router.post("/fairness", response_model=FairnessResponse)
async def compute_fairness(request: FairnessRequest) -> FairnessResponse:
    """Compute all fairness metrics for given predictions."""
    try:
        results = compute_all_metrics(
            predictions=request.predictions,
            labels=request.labels,
            groups=request.groups,
            scores=request.scores,
        )
        return FairnessResponse(
            metrics={name: result.to_dict() for name, result in results.items()}
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@router.post("/demographic", response_model=DemographicAnalysisResponse)
async def demographic_analysis(
    request: DemographicAnalysisRequest,
) -> DemographicAnalysisResponse:
    """Analyze predictions across demographic groups."""
    try:
        analyzer = DemographicAnalyzer()
        report = analyzer.analyze(
            predictions=request.predictions,
            labels=request.labels,
            groups=request.groups,
            attribute_name=request.attribute_name,
        )
        report_dict = report.to_dict()
        return DemographicAnalysisResponse(
            attribute=report_dict["attribute"],
            group_metrics=report_dict["group_metrics"],
            parity_gaps=report_dict["parity_gaps"],
            max_disparity=report_dict["max_disparity"],
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@router.post("/augment")
async def augment_data(request: BiasAugmentRequest) -> dict:
    """Generate counterfactual data augmentations."""
    try:
        augmenter = CounterfactualAugmenter()
        augmented_texts, augmented_labels = augmenter.augment_dataset(
            texts=request.texts,
            labels=request.labels,
            categories=request.categories,
        )
        return {
            "original_count": len(request.texts),
            "augmented_count": len(augmented_texts),
            "augmented_texts": augmented_texts[:100],  # Limit response size
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
