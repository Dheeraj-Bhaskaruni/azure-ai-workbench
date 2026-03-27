"""Azure OpenAI chat completion tool — used as a sub-agent LLM call."""

from __future__ import annotations

from typing import Any, Optional

from src.tools.base import Tool, ToolResult


class AzureOpenAIChatTool(Tool):
    """Invoke Azure OpenAI chat completion for a specific sub-task.

    This tool lets agents delegate focused reasoning tasks to a separate
    GPT-4o call without going through the full ReAct loop.
    """

    name = "azure_openai_chat"
    description = (
        "Send a prompt to Azure OpenAI GPT-4o and get a completion. "
        "Useful for focused summarisation, translation, classification, or generation tasks."
    )
    parameters_schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "prompt": {
                "type": "string",
                "description": "The user-facing prompt to send.",
            },
            "system_prompt": {
                "type": "string",
                "description": "Optional system prompt to set context.",
            },
            "temperature": {
                "type": "number",
                "description": "Sampling temperature (0-1, default: 0.1).",
            },
            "max_tokens": {
                "type": "integer",
                "description": "Maximum tokens in the response (default: 1024).",
            },
        },
        "required": ["prompt"],
    }

    def __init__(self, client: Optional[Any] = None) -> None:
        # Client is injected to support mocking in tests
        self._client = client

    async def execute(  # type: ignore[override]
        self,
        prompt: str,
        system_prompt: str = "You are a helpful assistant.",
        temperature: float = 0.1,
        max_tokens: int = 1024,
        **_: Any,
    ) -> ToolResult:
        if self._client is None:
            try:
                from src.azure_integration.openai_client import get_openai_client

                self._client = get_openai_client()
            except Exception as exc:  # noqa: BLE001
                return ToolResult.fail(f"Azure OpenAI not configured: {exc}")

        try:
            from openai import AsyncAzureOpenAI

            response = await self._client.chat.completions.create(
                model="gpt-4o",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt},
                ],
                temperature=temperature,
                max_tokens=max_tokens,
            )
            content = response.choices[0].message.content or ""
            return ToolResult.ok(
                content,
                model=response.model,
                prompt_tokens=response.usage.prompt_tokens if response.usage else 0,
                completion_tokens=response.usage.completion_tokens if response.usage else 0,
            )
        except Exception as exc:  # noqa: BLE001
            return ToolResult.fail(f"Azure OpenAI error: {exc}")
