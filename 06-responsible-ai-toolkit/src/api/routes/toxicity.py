"""Toxicity detection API endpoints."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from src.api.schemas import (
    RuleFilterRequest,
    RuleFilterResponse,
    ToxicityBatchRequest,
    ToxicityBatchResponse,
    ToxicityRequest,
    ToxicityResponse,
)
from src.toxicity.custom_rules import RuleAction, RuleBasedFilter
from src.toxicity.detector import ToxicityDetector

router = APIRouter(prefix="/toxicity", tags=["toxicity"])

_detector: ToxicityDetector | None = None


def get_detector() -> ToxicityDetector:
    global _detector
    if _detector is None:
        _detector = ToxicityDetector()
    return _detector


@router.post("/score", response_model=ToxicityResponse)
async def score_text(request: ToxicityRequest) -> ToxicityResponse:
    """Score a single text for toxicity."""
    try:
        detector = get_detector()
        result = detector.score(request.text)
        return ToxicityResponse(
            text=result.text[:200],
            score=result.score,
            label=result.label,
            is_toxic=result.is_toxic,
            details=result.details,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@router.post("/score/batch", response_model=ToxicityBatchResponse)
async def score_batch(request: ToxicityBatchRequest) -> ToxicityBatchResponse:
    """Score multiple texts for toxicity."""
    try:
        detector = get_detector()
        results = detector.score_batch(request.texts)
        return ToxicityBatchResponse(
            results=[
                ToxicityResponse(
                    text=r.text[:200],
                    score=r.score,
                    label=r.label,
                    is_toxic=r.is_toxic,
                    details=r.details,
                )
                for r in results
            ],
            summary={
                "total": len(results),
                "toxic_count": sum(1 for r in results if r.is_toxic),
                "average_score": sum(r.score for r in results) / len(results) if results else 0,
            },
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@router.post("/filter", response_model=RuleFilterResponse)
async def filter_text(request: RuleFilterRequest) -> RuleFilterResponse:
    """Apply rule-based filtering to text."""
    try:
        rule_filter = RuleBasedFilter()
        if request.blocklist:
            rule_filter.add_blocklist(request.blocklist)
        if request.allowlist:
            rule_filter.add_allowlist(request.allowlist)
        for name, pattern in request.regex_patterns.items():
            rule_filter.add_regex_rule(name, pattern, RuleAction.FLAG)

        result = rule_filter.check(request.text)
        return RuleFilterResponse(
            text=result.text[:200],
            is_blocked=result.is_blocked,
            is_flagged=result.is_flagged,
            action=result.action.value,
            matches=[m.to_dict() for m in result.matches],
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
