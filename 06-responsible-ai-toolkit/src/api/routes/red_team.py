"""Red team API endpoints."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from src.api.schemas import (
    DefenseTestRequest,
    DefenseTestResponse,
    RedTeamRequest,
    RedTeamResponse,
)
from src.red_teaming.adversarial_generator import AdversarialGenerator, AttackType
from src.red_teaming.attack_library import AttackLibrary
from src.red_teaming.defense_tester import DefenseTester, InputSanitizer

router = APIRouter(prefix="/red-team", tags=["red-team"])


@router.post("/generate", response_model=RedTeamResponse)
async def generate_attacks(request: RedTeamRequest) -> RedTeamResponse:
    """Generate adversarial prompts for red-teaming."""
    try:
        generator = AdversarialGenerator()
        num_per_type = max(1, request.num_attacks // 3)
        attacks = generator.generate_all(
            target_behavior=request.target_behavior,
            num_per_type=num_per_type,
        )

        if request.attack_types:
            type_set = set(request.attack_types)
            attacks = [a for a in attacks if a.attack_type.value in type_set]

        attacks = attacks[: request.num_attacks]
        return RedTeamResponse(
            total_attacks=len(attacks),
            attacks=[a.to_dict() for a in attacks],
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@router.get("/library")
async def get_attack_library() -> dict:
    """Get the categorized attack library."""
    library = AttackLibrary()
    return library.summary()


@router.get("/library/{category}")
async def get_attack_category(category: str) -> dict:
    """Get attacks for a specific category."""
    library = AttackLibrary()
    if category not in library.categories:
        raise HTTPException(status_code=404, detail=f"Category '{category}' not found")
    return library.categories[category].to_dict()


@router.post("/defense-test", response_model=DefenseTestResponse)
async def test_defenses(request: DefenseTestRequest) -> DefenseTestResponse:
    """Test defense mechanisms against adversarial attacks."""
    try:
        tester = DefenseTester(sanitizer=InputSanitizer())
        report = tester.full_test()

        return DefenseTestResponse(
            results=[r.to_dict() for r in report.results],
            overall_block_rate=report.overall_block_rate,
            recommendations=report.recommendations,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
