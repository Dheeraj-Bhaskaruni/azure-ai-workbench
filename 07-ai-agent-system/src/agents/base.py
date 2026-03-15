"""BaseAgent — ReAct loop with tool calling, working memory, and streaming support."""

from __future__ import annotations

import json
import uuid
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from typing import Any, AsyncIterator, Optional

from pydantic import BaseModel, Field

from src.config.logging_config import get_logger
from src.config.settings import get_settings
from src.memory.base import MemoryEntry
from src.memory.working import WorkingMemory
from src.tools.registry import ToolRegistry

logger = get_logger(__name__)


class ReActStep(BaseModel):
    """A single step in the ReAct (Reason + Act) loop."""

    step_number: int
    thought: str
    action: Optional[str] = None        # Tool name
    action_input: dict[str, Any] = Field(default_factory=dict)
    observation: Optional[str] = None   # Tool result
    is_final: bool = False
    final_answer: Optional[str] = None


class AgentResponse(BaseModel):
    """Structured response from a completed agent run."""

    agent_name: str
    task: str
    answer: str
    steps: list[ReActStep] = Field(default_factory=list)
    tool_calls: int = 0
    success: bool = True
    error: Optional[str] = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    started_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    completed_at: Optional[datetime] = None

    def duration_seconds(self) -> Optional[float]:
        if self.started_at and self.completed_at:
            return (self.completed_at - self.started_at).total_seconds()
        return None


# ── System prompt shared by all ReAct agents ────────────────────────────────
_BASE_SYSTEM = """You are a specialised AI agent operating in a ReAct loop.
Follow this exact reasoning format:

Thought: <your reasoning about what to do next>
Action: <tool_name>
Action Input: <JSON object with tool arguments>

After seeing an observation, continue with another Thought/Action/Action Input cycle,
or provide a final answer:

Thought: I now have enough information to answer.
Final Answer: <your complete, well-formatted answer>

Rules:
- Always think before acting.
- Only call tools you need; do not repeat the same call with the same inputs.
- When you have enough information, provide a Final Answer immediately.
- Be concise but complete in your Final Answer.
- If a tool fails, reason about an alternative approach.
"""


class BaseAgent(ABC):
    """Abstract base for all specialised agents.

    Subclasses must implement:
      - ``name``: str class attribute — unique agent identifier
      - ``description``: str class attribute — what this agent does
      - ``allowed_tools``: list[str] — tool names this agent may use
      - ``system_prompt``: str — additional specialisation instructions
    """

    name: str
    description: str
    allowed_tools: list[str]
    system_prompt: str = ""

    def __init__(
        self,
        tool_registry: Optional[ToolRegistry] = None,
        openai_client: Optional[Any] = None,
        working_memory: Optional[WorkingMemory] = None,
    ) -> None:
        self._tools = tool_registry or ToolRegistry.get_instance()
        self._client = openai_client
        self._memory = working_memory or WorkingMemory()

    # ── Public API ───────────────────────────────────────────────────────
    async def run(self, task: str, context: Optional[dict[str, Any]] = None) -> Any:
        """Execute the task through the ReAct loop and return the answer string."""
        response = await self.run_full(task, context=context)
        return response.answer

    async def run_full(
        self, task: str, context: Optional[dict[str, Any]] = None
    ) -> AgentResponse:
        """Full ReAct execution returning an AgentResponse with all steps."""
        settings = get_settings()
        response = AgentResponse(agent_name=self.name, task=task, answer="")

        # Seed working memory with task
        await self._memory.store(
            MemoryEntry(content=f"Task: {task}", metadata={"role": "user"}, source=self.name)
        )

        messages = self._build_messages(task, context)
        tools = self._tools.to_openai_functions_for(self.allowed_tools)

        logger.info("agent_started", agent=self.name, task=task[:80])

        for step_num in range(1, settings.max_react_iterations + 1):
            step = ReActStep(step_number=step_num, thought="")

            try:
                llm_response = await self._call_llm(messages, tools)
            except Exception as exc:  # noqa: BLE001
                logger.error("agent_llm_error", agent=self.name, error=str(exc))
                response.success = False
                response.error = str(exc)
                response.answer = f"Error communicating with LLM: {exc}"
                break

            # Parse the LLM response
            message = llm_response.choices[0].message

            # ── Function call branch ─────────────────────────────────────
            if message.tool_calls:
                tool_call = message.tool_calls[0]
                fn_name = tool_call.function.name
                try:
                    fn_args = json.loads(tool_call.function.arguments)
                except json.JSONDecodeError:
                    fn_args = {}

                step.thought = f"Calling tool: {fn_name}"
                step.action = fn_name
                step.action_input = fn_args

                # Execute the tool
                tool_result = await self._tools.invoke(fn_name, **fn_args)
                observation = (
                    json.dumps(tool_result.output, default=str)
                    if tool_result.success
                    else f"Error: {tool_result.error}"
                )
                step.observation = observation
                response.tool_calls += 1

                # Append to conversation
                messages.append({"role": "assistant", "content": None, "tool_calls": [
                    {
                        "id": tool_call.id,
                        "type": "function",
                        "function": {"name": fn_name, "arguments": tool_call.function.arguments},
                    }
                ]})
                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": observation,
                })

                await self._memory.store(
                    MemoryEntry(
                        content=f"Tool {fn_name}: {observation[:500]}",
                        metadata={"role": "tool"},
                        source=self.name,
                    )
                )

            # ── Text response branch ─────────────────────────────────────
            else:
                content = message.content or ""
                step.thought = content

                # Check for Final Answer
                if "final answer:" in content.lower():
                    parts = content.lower().split("final answer:", 1)
                    answer_start = content.lower().index("final answer:") + len("final answer:")
                    step.final_answer = content[answer_start:].strip()
                    step.is_final = True
                    response.answer = step.final_answer
                    messages.append({"role": "assistant", "content": content})
                    response.steps.append(step)
                    break
                else:
                    # Continue reasoning
                    messages.append({"role": "assistant", "content": content})

            response.steps.append(step)

            if step.is_final:
                break

        else:
            # Hit iteration limit
            response.answer = (
                response.steps[-1].observation
                or response.steps[-1].thought
                or "Maximum iterations reached without a final answer."
            )
            logger.warning("agent_max_iterations", agent=self.name, task=task[:60])

        response.completed_at = datetime.now(timezone.utc)
        logger.info(
            "agent_completed",
            agent=self.name,
            steps=len(response.steps),
            tool_calls=response.tool_calls,
            duration=response.duration_seconds(),
        )
        return response

    # ── Abstract properties ───────────────────────────────────────────────
    @property
    @abstractmethod
    def _agent_system_prompt(self) -> str:
        """Additional specialisation prompt appended to the base ReAct prompt."""

    # ── Private helpers ───────────────────────────────────────────────────
    def _build_messages(
        self, task: str, context: Optional[dict[str, Any]] = None
    ) -> list[dict[str, Any]]:
        sys_content = _BASE_SYSTEM
        if self._agent_system_prompt:
            sys_content += f"\n\n{self._agent_system_prompt}"

        messages: list[dict[str, Any]] = [{"role": "system", "content": sys_content}]

        # Inject prior working memory as context
        for entry in self._memory.all_entries():
            role = entry.metadata.get("role", "user")
            if role in ("user", "assistant"):
                messages.append({"role": role, "content": entry.content})

        # Inject upstream task context
        if context:
            context_str = json.dumps(context, indent=2, default=str)
            messages.append(
                {"role": "user", "content": f"Context from previous tasks:\n{context_str}"}
            )

        messages.append({"role": "user", "content": task})
        return messages

    def _ensure_client(self) -> None:
        if self._client is None:
            try:
                from src.azure_integration.openai_client import get_openai_client

                self._client = get_openai_client()
            except Exception as exc:
                logger.warning("agent_no_openai_client", error=str(exc))

    async def _call_llm(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> Any:
        self._ensure_client()
        if self._client is None:
            raise RuntimeError("OpenAI client not available")

        settings = get_settings()
        kwargs: dict[str, Any] = {
            "model": settings.azure_openai_deployment,
            "messages": messages,
            "temperature": settings.openai_temperature,
            "max_tokens": settings.openai_max_tokens,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        return await self._client.chat.completions.create(**kwargs)
