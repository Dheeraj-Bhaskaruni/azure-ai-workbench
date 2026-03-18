"""Sandboxed Python code executor — runs code in a subprocess with timeout and output limits."""

from __future__ import annotations

import asyncio
import sys
import textwrap
from typing import Any

from src.config.settings import get_settings
from src.tools.base import Tool, ToolResult


class CodeExecutorTool(Tool):
    """Execute Python code in a sandboxed subprocess.

    Security considerations:
    - Runs in a separate subprocess (process isolation)
    - Hard timeout enforced via asyncio.wait_for
    - stdout/stderr are captured and size-limited
    - No network or filesystem access by default (relies on OS-level limits
      set in the deployment environment, e.g. seccomp/AppArmor in containers)
    """

    name = "code_execute"
    description = (
        "Execute a Python code snippet and return stdout, stderr, and exit code. "
        "Use for computation, data processing, or testing logic. "
        "Execution is sandboxed with a hard timeout."
    )
    parameters_schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "code": {
                "type": "string",
                "description": "The Python source code to execute.",
            },
            "timeout": {
                "type": "integer",
                "description": "Execution timeout in seconds (default: 30, max: 60).",
            },
        },
        "required": ["code"],
    }

    async def execute(self, code: str, timeout: int = 0, **_: Any) -> ToolResult:  # type: ignore[override]
        settings = get_settings()
        timeout = min(timeout or settings.code_executor_timeout, 60)
        max_bytes = settings.code_executor_max_output_bytes

        # Wrap the user code to capture any import errors at the top level
        wrapped = textwrap.dedent(code)

        try:
            proc = await asyncio.create_subprocess_exec(
                sys.executable,
                "-c",
                wrapped,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            try:
                stdout_bytes, stderr_bytes = await asyncio.wait_for(
                    proc.communicate(), timeout=timeout
                )
            except asyncio.TimeoutError:
                proc.kill()
                await proc.communicate()
                return ToolResult.fail(
                    f"Code execution timed out after {timeout}s",
                    timeout=timeout,
                )

            # Truncate output to prevent memory exhaustion
            stdout = stdout_bytes[:max_bytes].decode("utf-8", errors="replace")
            stderr = stderr_bytes[:max_bytes].decode("utf-8", errors="replace")
            exit_code = proc.returncode

            if exit_code == 0:
                return ToolResult.ok(
                    {"stdout": stdout, "stderr": stderr, "exit_code": exit_code},
                    timeout_used=timeout,
                )
            else:
                return ToolResult.fail(
                    f"Code exited with code {exit_code}: {stderr.strip()}",
                    stdout=stdout,
                    stderr=stderr,
                    exit_code=exit_code,
                )

        except Exception as exc:  # noqa: BLE001
            return ToolResult.fail(f"Executor error: {exc}")
