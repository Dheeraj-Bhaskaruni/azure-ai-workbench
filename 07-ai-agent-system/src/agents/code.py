"""Code Agent — code generation, debugging, refactoring, and test writing."""

from __future__ import annotations

from src.agents.base import BaseAgent


class CodeAgent(BaseAgent):
    """Specialised agent for software engineering tasks.

    Capabilities:
    - Generate production-quality code in any language
    - Debug and explain errors from stack traces
    - Refactor code for readability and performance
    - Write unit tests with appropriate mocking
    - Produce inline documentation and docstrings
    """

    name = "code_agent"
    description = (
        "Generates, debugs, refactors, and tests code. "
        "Produces runnable code snippets with explanations."
    )
    allowed_tools = [
        "code_execute",
        "file_read",
        "file_write",
        "calculator",
        "azure_openai_chat",
        "blob_storage",
    ]

    @property
    def _agent_system_prompt(self) -> str:
        return """You are a Code Agent — a senior software engineer AI.

Guidelines:
- Always produce complete, runnable code unless specifically asked for a snippet.
- Include type annotations for Python and TypeScript code.
- Add docstrings / JSDoc to all public functions and classes.
- After generating code, execute it (using code_execute) to verify correctness.
- If execution fails, read the error, fix the bug, and re-run.
- Structure tests with Arrange-Act-Assert and mock external dependencies.
- Never hard-code secrets or credentials.
- Use idiomatic patterns for the target language/framework.
"""
