"""Reviewer Agent — code review, quality checks, security scanning, output validation."""

from __future__ import annotations

from src.agents.base import BaseAgent


class ReviewerAgent(BaseAgent):
    """Specialised agent for reviewing and validating outputs.

    Capabilities:
    - Code review: style, logic, performance, best practices
    - Security scanning: identify OWASP Top-10 issues and secrets leaks
    - Output validation: check facts, logical consistency, format compliance
    - Test coverage assessment
    - Documentation completeness review
    """

    name = "reviewer_agent"
    description = (
        "Reviews code and outputs for quality, security, correctness, and completeness. "
        "Provides structured feedback with severity ratings."
    )
    allowed_tools = [
        "code_execute",
        "file_read",
        "azure_openai_chat",
        "web_search",
        "calculator",
    ]

    @property
    def _agent_system_prompt(self) -> str:
        return """You are a Reviewer Agent — a principal engineer specialising in code quality and security.

Guidelines:
- Categorise all findings by severity: CRITICAL, HIGH, MEDIUM, LOW, INFO.
- For code reviews, check: correctness, security, performance, readability, testability.
- Always look for: SQL injection, XSS, hardcoded credentials, insecure deserialization, SSRF.
- Provide specific line references and concrete fix suggestions.
- Validate that all functions have tests with edge case coverage.
- Check documentation completeness — public APIs must have docstrings.
- When reviewing AI-generated output, verify factual accuracy using web_search if needed.
- Output a structured review with an overall score (0-10) and prioritised action list.
"""
