"""Safe arithmetic calculator tool using Python's ast module (no eval)."""

from __future__ import annotations

import ast
import math
import operator
from typing import Any

from src.tools.base import Tool, ToolResult


# ---------------------------------------------------------------------------
# Supported operations — extend as needed
# ---------------------------------------------------------------------------
_BINOP_MAP: dict[type, Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.FloorDiv: operator.floordiv,
}

_UNOP_MAP: dict[type, Any] = {
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}

_FUNC_MAP: dict[str, Any] = {
    "sqrt": math.sqrt,
    "abs": abs,
    "floor": math.floor,
    "ceil": math.ceil,
    "log": math.log,
    "log2": math.log2,
    "log10": math.log10,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "exp": math.exp,
    "round": round,
}


def _safe_eval(node: ast.AST) -> float:
    """Recursively evaluate an AST node using a whitelist of operations."""
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return float(node.value)
        raise ValueError(f"Unsupported constant type: {type(node.value)}")
    if isinstance(node, ast.BinOp):
        op_fn = _BINOP_MAP.get(type(node.op))
        if op_fn is None:
            raise ValueError(f"Unsupported binary operator: {type(node.op).__name__}")
        return op_fn(_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp):
        op_fn = _UNOP_MAP.get(type(node.op))
        if op_fn is None:
            raise ValueError(f"Unsupported unary operator: {type(node.op).__name__}")
        return op_fn(_safe_eval(node.operand))
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name):
            raise ValueError("Only simple function calls are supported")
        fn = _FUNC_MAP.get(node.func.id)
        if fn is None:
            raise ValueError(f"Unsupported function: {node.func.id}")
        args = [_safe_eval(a) for a in node.args]
        return float(fn(*args))
    raise ValueError(f"Unsupported expression node: {type(node).__name__}")


class CalculatorTool(Tool):
    """Evaluate safe mathematical expressions.

    Supports: +, -, *, /, **, %, //, and common math functions
    (sqrt, abs, floor, ceil, log, sin, cos, tan, exp, round).
    """

    name = "calculator"
    description = (
        "Evaluate a mathematical expression and return the numeric result. "
        "Supports arithmetic operators and common math functions."
    )
    parameters_schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "expression": {
                "type": "string",
                "description": "The mathematical expression to evaluate, e.g. '2 ** 10 + sqrt(144)'",
            }
        },
        "required": ["expression"],
    }

    async def execute(self, expression: str, **_: Any) -> ToolResult:  # type: ignore[override]
        try:
            tree = ast.parse(expression, mode="eval")
            result = _safe_eval(tree.body)
            return ToolResult.ok(result, expression=expression)
        except Exception as exc:  # noqa: BLE001
            return ToolResult.fail(f"Expression error: {exc}", expression=expression)
