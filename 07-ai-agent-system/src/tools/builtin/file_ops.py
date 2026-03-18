"""File read and write tools with path sanitisation."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from src.tools.base import Tool, ToolResult

# Restrict file operations to a safe workspace directory
_WORKSPACE = Path(os.environ.get("AGENT_WORKSPACE", "/tmp/agent_workspace"))


def _safe_path(relative: str) -> Path:
    """Resolve a relative path within the workspace, rejecting path traversal."""
    resolved = (_WORKSPACE / relative).resolve()
    if not str(resolved).startswith(str(_WORKSPACE.resolve())):
        raise ValueError(f"Path traversal detected: {relative!r}")
    return resolved


class FileReadTool(Tool):
    """Read the contents of a file within the agent workspace."""

    name = "file_read"
    description = "Read the text content of a file. Path is relative to the agent workspace."
    parameters_schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Relative file path within the workspace."},
            "encoding": {"type": "string", "description": "File encoding (default: utf-8)."},
        },
        "required": ["path"],
    }

    async def execute(self, path: str, encoding: str = "utf-8", **_: Any) -> ToolResult:  # type: ignore[override]
        try:
            safe = _safe_path(path)
            if not safe.exists():
                return ToolResult.fail(f"File not found: {path}")
            content = safe.read_text(encoding=encoding)
            return ToolResult.ok(content, path=str(path), size=len(content))
        except ValueError as exc:
            return ToolResult.fail(str(exc))
        except Exception as exc:  # noqa: BLE001
            return ToolResult.fail(f"Read error: {exc}")


class FileWriteTool(Tool):
    """Write text content to a file within the agent workspace."""

    name = "file_write"
    description = "Write or overwrite a file in the agent workspace. Creates parent directories."
    parameters_schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Relative file path."},
            "content": {"type": "string", "description": "Text content to write."},
            "encoding": {"type": "string", "description": "File encoding (default: utf-8)."},
        },
        "required": ["path", "content"],
    }

    async def execute(self, path: str, content: str, encoding: str = "utf-8", **_: Any) -> ToolResult:  # type: ignore[override]
        try:
            safe = _safe_path(path)
            _WORKSPACE.mkdir(parents=True, exist_ok=True)
            safe.parent.mkdir(parents=True, exist_ok=True)
            safe.write_text(content, encoding=encoding)
            return ToolResult.ok(
                {"written": len(content), "path": str(path)},
                path=str(path),
            )
        except ValueError as exc:
            return ToolResult.fail(str(exc))
        except Exception as exc:  # noqa: BLE001
            return ToolResult.fail(f"Write error: {exc}")
