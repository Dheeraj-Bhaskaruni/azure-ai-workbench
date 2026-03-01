"""Side-by-side model comparison FastAPI server.

Serves two models simultaneously for A/B comparison through
a REST API with async generation and voting.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from src.config.logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class ComparisonEntry:
    """A single comparison between two models."""

    id: str
    prompt: str
    response_a: str
    response_b: str
    model_a_name: str
    model_b_name: str
    model_a_time: float
    model_b_time: float
    vote: Optional[str] = None  # "a", "b", "tie", "both_bad"
    timestamp: float = 0.0


class ComparisonStore:
    """In-memory store for comparison results."""

    def __init__(self):
        self.comparisons: Dict[str, ComparisonEntry] = {}

    def add(self, entry: ComparisonEntry) -> None:
        self.comparisons[entry.id] = entry

    def get(self, comparison_id: str) -> Optional[ComparisonEntry]:
        return self.comparisons.get(comparison_id)

    def vote(self, comparison_id: str, vote: str) -> bool:
        entry = self.comparisons.get(comparison_id)
        if entry is None:
            return False
        entry.vote = vote
        return True

    def get_stats(self) -> Dict[str, Any]:
        total = len(self.comparisons)
        voted = [c for c in self.comparisons.values() if c.vote]
        votes_a = sum(1 for c in voted if c.vote == "a")
        votes_b = sum(1 for c in voted if c.vote == "b")
        ties = sum(1 for c in voted if c.vote == "tie")
        both_bad = sum(1 for c in voted if c.vote == "both_bad")

        return {
            "total_comparisons": total,
            "total_voted": len(voted),
            "votes_model_a": votes_a,
            "votes_model_b": votes_b,
            "ties": ties,
            "both_bad": both_bad,
        }


def create_comparison_app(
    model_a=None,
    model_b=None,
    tokenizer_a=None,
    tokenizer_b=None,
    model_a_name: str = "Model A",
    model_b_name: str = "Model B",
) -> Any:
    """Create a FastAPI application for side-by-side model comparison.

    Args:
        model_a: First model.
        model_b: Second model.
        tokenizer_a: First tokenizer.
        tokenizer_b: Second tokenizer.
        model_a_name: Display name for model A.
        model_b_name: Display name for model B.

    Returns:
        FastAPI application instance.
    """
    from fastapi import FastAPI, HTTPException
    from fastapi.middleware.cors import CORSMiddleware
    from pydantic import BaseModel as PydanticBaseModel

    app = FastAPI(
        title="LLM Comparison Server",
        description="Side-by-side comparison of two language models",
        version="1.0.0",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    store = ComparisonStore()

    # Import generator
    from src.inference.generator import SamplingParams, TextGenerator

    generator_a = TextGenerator(model=model_a, tokenizer=tokenizer_a) if model_a else None
    generator_b = TextGenerator(model=model_b, tokenizer=tokenizer_b) if model_b else None

    class CompareRequest(PydanticBaseModel):
        prompt: str
        max_new_tokens: int = 256
        temperature: float = 0.7
        top_p: float = 0.9
        system_prompt: Optional[str] = None
        blind: bool = True  # Randomize model order

    class CompareResponse(PydanticBaseModel):
        comparison_id: str
        prompt: str
        response_a: str
        response_b: str
        model_a_label: str
        model_b_label: str
        time_a: float
        time_b: float

    class VoteRequest(PydanticBaseModel):
        vote: str  # "a", "b", "tie", "both_bad"

    class VoteResponse(PydanticBaseModel):
        success: bool
        model_a_name: str
        model_b_name: str

    @app.post("/compare", response_model=CompareResponse)
    async def compare(request: CompareRequest):
        """Generate responses from both models for comparison."""
        params = SamplingParams(
            max_new_tokens=request.max_new_tokens,
            temperature=request.temperature,
            top_p=request.top_p,
        )

        prompt = request.prompt
        if request.system_prompt:
            prompt = f"{request.system_prompt}\n\n{prompt}"

        # Generate from model A
        time_a = 0.0
        response_a = "Model A not loaded"
        if generator_a:
            start = time.time()
            result_a = generator_a.generate(prompt, params)
            time_a = time.time() - start
            response_a = result_a.text

        # Generate from model B
        time_b = 0.0
        response_b = "Model B not loaded"
        if generator_b:
            start = time.time()
            result_b = generator_b.generate(prompt, params)
            time_b = time.time() - start
            response_b = result_b.text

        # Optionally blind the comparison
        import random

        if request.blind and random.random() > 0.5:
            response_a, response_b = response_b, response_a
            time_a, time_b = time_b, time_a
            actual_a_name = model_b_name
            actual_b_name = model_a_name
        else:
            actual_a_name = model_a_name
            actual_b_name = model_b_name

        comparison_id = str(uuid.uuid4())
        entry = ComparisonEntry(
            id=comparison_id,
            prompt=request.prompt,
            response_a=response_a,
            response_b=response_b,
            model_a_name=actual_a_name,
            model_b_name=actual_b_name,
            model_a_time=time_a,
            model_b_time=time_b,
            timestamp=time.time(),
        )
        store.add(entry)

        return CompareResponse(
            comparison_id=comparison_id,
            prompt=request.prompt,
            response_a=response_a,
            response_b=response_b,
            model_a_label="Response A",
            model_b_label="Response B",
            time_a=round(time_a, 3),
            time_b=round(time_b, 3),
        )

    @app.post("/vote/{comparison_id}", response_model=VoteResponse)
    async def vote(comparison_id: str, request: VoteRequest):
        """Submit a vote for a comparison."""
        if request.vote not in {"a", "b", "tie", "both_bad"}:
            raise HTTPException(status_code=400, detail="Invalid vote")

        success = store.vote(comparison_id, request.vote)
        if not success:
            raise HTTPException(status_code=404, detail="Comparison not found")

        entry = store.get(comparison_id)
        return VoteResponse(
            success=True,
            model_a_name=entry.model_a_name,
            model_b_name=entry.model_b_name,
        )

    @app.get("/stats")
    async def stats():
        """Get comparison statistics."""
        return store.get_stats()

    @app.get("/health")
    async def health():
        """Health check."""
        return {
            "status": "healthy",
            "model_a": model_a_name,
            "model_b": model_b_name,
            "model_a_loaded": generator_a is not None,
            "model_b_loaded": generator_b is not None,
        }

    return app
