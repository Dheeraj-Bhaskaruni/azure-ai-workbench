"""Explainability API endpoints."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from src.api.schemas import (
    ChainOfThoughtRequest,
    ChainOfThoughtResponse,
    CounterfactualRequest,
    CounterfactualResponse,
)
from src.explainability.chain_of_thought import (
    ChainOfThoughtExtractor,
    ChainOfThoughtValidator,
)

router = APIRouter(prefix="/explainability", tags=["explainability"])


@router.post("/chain-of-thought", response_model=ChainOfThoughtResponse)
async def analyze_chain_of_thought(
    request: ChainOfThoughtRequest,
) -> ChainOfThoughtResponse:
    """Extract and validate chain-of-thought reasoning steps."""
    try:
        extractor = ChainOfThoughtExtractor()
        cot = extractor.extract(request.text)

        validator = ChainOfThoughtValidator()
        cot = validator.validate(cot)

        cot_dict = cot.to_dict()
        return ChainOfThoughtResponse(
            num_steps=cot_dict["num_steps"],
            is_valid=cot_dict["is_valid"],
            overall_confidence=cot_dict["overall_confidence"],
            steps=cot_dict["steps"],
            validation_summary=cot_dict["validation_summary"],
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@router.get("/methods")
async def list_methods() -> dict:
    """List available explainability methods."""
    return {
        "attribution_methods": [
            "integrated_gradients",
            "gradient_input",
            "attention_rollout",
        ],
        "feature_importance_methods": ["LIME", "SHAP"],
        "other_methods": [
            "counterfactual",
            "chain_of_thought",
            "attention_visualization",
        ],
    }
