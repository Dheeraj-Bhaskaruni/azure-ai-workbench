"""Tests for the sandboxed code executor tool."""

from __future__ import annotations

import pytest

from src.tools.builtin.code_executor import CodeExecutorTool


@pytest.fixture
def executor():
    return CodeExecutorTool()


async def test_simple_print(executor: CodeExecutorTool):
    result = await executor.execute(code="print('hello world')")
    assert result.success is True
    assert "hello world" in result.output["stdout"]


async def test_arithmetic_output(executor: CodeExecutorTool):
    result = await executor.execute(code="print(2 + 2)")
    assert result.success is True
    assert "4" in result.output["stdout"]


async def test_syntax_error(executor: CodeExecutorTool):
    result = await executor.execute(code="def bad_function(")
    assert result.success is False
    assert result.error is not None


async def test_runtime_exception(executor: CodeExecutorTool):
    result = await executor.execute(code="raise ValueError('test error')")
    assert result.success is False
    assert "ValueError" in result.error or "test error" in result.error


async def test_timeout(executor: CodeExecutorTool):
    result = await executor.execute(code="import time; time.sleep(100)", timeout=1)
    assert result.success is False
    assert "timed out" in result.error.lower()


async def test_multi_line_code(executor: CodeExecutorTool):
    code = """
x = [i**2 for i in range(5)]
print(sum(x))
"""
    result = await executor.execute(code=code)
    assert result.success is True
    assert "30" in result.output["stdout"]


async def test_import_stdlib(executor: CodeExecutorTool):
    code = "import json; print(json.dumps({'key': 'value'}))"
    result = await executor.execute(code=code)
    assert result.success is True
    assert "key" in result.output["stdout"]


async def test_exit_code_captured(executor: CodeExecutorTool):
    result = await executor.execute(code="print('ok')")
    assert result.output["exit_code"] == 0
