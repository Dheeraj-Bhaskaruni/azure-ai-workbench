"""Base Tool class, ToolResult, and @tool decorator for building agent tools."""

from __future__ import annotations

import functools
import inspect
from abc import ABC, abstractmethod
from typing import Any, Callable, Optional

from pydantic import BaseModel, Field


class ToolResult(BaseModel):
    """Standardised response returned by every tool invocation."""

    success: bool
    output: Any = None
    error: Optional[str] = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def ok(cls, output: Any, **metadata: Any) -> "ToolResult":
        return cls(success=True, output=output, metadata=metadata)

    @classmethod
    def fail(cls, error: str, **metadata: Any) -> "ToolResult":
        return cls(success=False, error=error, metadata=metadata)


class Tool(ABC):
    """Abstract base for all agent tools.

    Each concrete tool must declare:
      - name: unique snake_case identifier
      - description: plain-English summary used in function-calling schemas
      - parameters_schema: JSON Schema dict describing the input arguments
    """

    name: str
    description: str
    parameters_schema: dict[str, Any]

    @abstractmethod
    async def execute(self, **kwargs: Any) -> ToolResult:
        """Execute the tool and return a ToolResult."""

    def to_openai_function(self) -> dict[str, Any]:
        """Render the tool as an OpenAI function-calling descriptor."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters_schema,
            },
        }


# ---------------------------------------------------------------------------
# @tool decorator — turns any async function into a Tool instance
# ---------------------------------------------------------------------------

def tool(
    name: Optional[str] = None,
    description: Optional[str] = None,
) -> Callable[[Callable[..., Any]], "FunctionTool"]:
    """Decorator that wraps an async function as a Tool.

    Usage::

        @tool(name="add_numbers", description="Add two integers.")
        async def add(a: int, b: int) -> int:
            return a + b
    """

    def decorator(fn: Callable[..., Any]) -> "FunctionTool":
        tool_name = name or fn.__name__
        tool_description = description or (fn.__doc__ or "").strip()
        sig = inspect.signature(fn)

        # Build a minimal JSON-Schema from type annotations
        props: dict[str, Any] = {}
        required: list[str] = []
        for param_name, param in sig.parameters.items():
            annotation = param.annotation
            json_type = _py_type_to_json(annotation)
            props[param_name] = {"type": json_type}
            if param.default is inspect.Parameter.empty:
                required.append(param_name)

        schema: dict[str, Any] = {
            "type": "object",
            "properties": props,
        }
        if required:
            schema["required"] = required

        return FunctionTool(
            fn=fn,
            tool_name=tool_name,
            tool_description=tool_description,
            schema=schema,
        )

    return decorator


def _py_type_to_json(annotation: Any) -> str:
    """Map Python type annotations to JSON Schema type strings."""
    mapping = {
        int: "integer",
        float: "number",
        bool: "boolean",
        str: "string",
        list: "array",
        dict: "object",
    }
    return mapping.get(annotation, "string")


class FunctionTool(Tool):
    """A Tool backed by a plain async function (created via @tool decorator)."""

    def __init__(
        self,
        fn: Callable[..., Any],
        tool_name: str,
        tool_description: str,
        schema: dict[str, Any],
    ) -> None:
        self._fn = fn
        self.name = tool_name
        self.description = tool_description
        self.parameters_schema = schema

    async def execute(self, **kwargs: Any) -> ToolResult:
        try:
            result = await self._fn(**kwargs)
            return ToolResult.ok(result)
        except Exception as exc:  # noqa: BLE001
            return ToolResult.fail(str(exc))
