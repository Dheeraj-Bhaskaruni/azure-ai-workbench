"""Tests for the ToolRegistry."""

from __future__ import annotations

import pytest

from src.tools.base import Tool, ToolResult
from src.tools.registry import ToolRegistry


class EchoTool(Tool):
    name = "echo"
    description = "Echoes the input."
    parameters_schema = {
        "type": "object",
        "properties": {"message": {"type": "string"}},
        "required": ["message"],
    }

    async def execute(self, message: str = "", **_) -> ToolResult:
        return ToolResult.ok(message)


class FailingTool(Tool):
    name = "failing"
    description = "Always fails."
    parameters_schema = {"type": "object", "properties": {}}

    async def execute(self, **_) -> ToolResult:
        raise RuntimeError("Intentional failure")


@pytest.fixture
def registry():
    return ToolRegistry()


def test_register_and_list(registry: ToolRegistry):
    registry.register(EchoTool())
    assert "echo" in registry
    assert len(registry) == 1
    assert registry.list_names() == ["echo"]


def test_unregister(registry: ToolRegistry):
    registry.register(EchoTool())
    registry.unregister("echo")
    assert "echo" not in registry
    assert len(registry) == 0


def test_get_existing_tool(registry: ToolRegistry):
    tool = EchoTool()
    registry.register(tool)
    assert registry.get("echo") is tool


def test_get_missing_tool(registry: ToolRegistry):
    assert registry.get("nonexistent") is None


async def test_invoke_success(registry: ToolRegistry):
    registry.register(EchoTool())
    result = await registry.invoke("echo", message="hello")
    assert result.success is True
    assert result.output == "hello"


async def test_invoke_missing_tool(registry: ToolRegistry):
    result = await registry.invoke("missing_tool")
    assert result.success is False
    assert "Unknown tool" in result.error


async def test_invoke_failing_tool(registry: ToolRegistry):
    registry.register(FailingTool())
    result = await registry.invoke("failing")
    assert result.success is False
    assert "Intentional failure" in result.error


def test_to_openai_functions(registry: ToolRegistry):
    registry.register(EchoTool())
    funcs = registry.to_openai_functions()
    assert len(funcs) == 1
    assert funcs[0]["type"] == "function"
    assert funcs[0]["function"]["name"] == "echo"


def test_to_openai_functions_for_subset(registry: ToolRegistry):
    registry.register(EchoTool())
    registry.register(FailingTool())
    funcs = registry.to_openai_functions_for(["echo"])
    assert len(funcs) == 1
    assert funcs[0]["function"]["name"] == "echo"


def test_singleton():
    r1 = ToolRegistry.get_instance()
    r2 = ToolRegistry.get_instance()
    assert r1 is r2


def test_overwrite_registration(registry: ToolRegistry):
    registry.register(EchoTool())
    registry.register(EchoTool())  # re-register same name
    assert len(registry) == 1
