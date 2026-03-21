"""Interactive chat route — conversational interface to the agent system."""

from __future__ import annotations

import uuid
from typing import Any

from fastapi import APIRouter, Depends

from src.api.schemas import ChatRequest, ChatResponse

router = APIRouter(prefix="/chat", tags=["Chat"])

# In-memory conversation store (replace with Cosmos DB for production persistence)
_conversations: dict[str, list[dict[str, str]]] = {}


def _get_orchestrator() -> Any:
    from src.api.main import get_orchestrator

    return get_orchestrator()


@router.post("", response_model=ChatResponse)
async def chat(
    request: ChatRequest,
    orchestrator: Any = Depends(_get_orchestrator),
) -> ChatResponse:
    """Send a message to the agent system and receive a response."""
    conv_id = request.conversation_id or str(uuid.uuid4())

    # Build conversation context from history
    history = _conversations.get(conv_id, [])
    context: dict[str, Any] = {"conversation_history": history} if history else {}

    # Route to specific agent or orchestrator
    if request.agent_name:
        try:
            agent_response = await orchestrator.invoke_agent(
                request.agent_name, request.message, context=context
            )
            answer = agent_response.answer
            agent_used = agent_response.agent_name
            steps = [s.model_dump() for s in agent_response.steps]
            tool_calls = agent_response.tool_calls
        except ValueError as exc:
            answer = str(exc)
            agent_used = "orchestrator"
            steps = []
            tool_calls = 0
    else:
        # Use orchestrator for automatic routing
        result = await orchestrator.execute_now(goal=request.message, context=context)
        answer = result.get("result", {}).get("answer", "No answer generated.") if result.get("result") else result.get("error", "Unknown error")
        agent_used = "orchestrator"
        steps = []
        tool_calls = 0

    # Update conversation history
    history.append({"role": "user", "content": request.message})
    history.append({"role": "assistant", "content": answer})
    _conversations[conv_id] = history[-20:]  # Keep last 20 turns

    return ChatResponse(
        conversation_id=conv_id,
        message=answer,
        agent_name=agent_used,
        steps=steps,
        tool_calls=tool_calls,
    )
