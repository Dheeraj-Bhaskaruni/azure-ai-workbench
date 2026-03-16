"""Research Agent — web search, document analysis, fact extraction, summarisation."""

from __future__ import annotations

from src.agents.base import BaseAgent


class ResearchAgent(BaseAgent):
    """Specialised agent for information retrieval and synthesis.

    Capabilities:
    - Web search and fact finding
    - Document summarisation and key-point extraction
    - Cross-source synthesis and contradiction detection
    - Citation and source tracking
    """

    name = "research_agent"
    description = (
        "Searches the web and analyses documents to find facts, summarise content, "
        "and synthesise information from multiple sources."
    )
    allowed_tools = [
        "web_search",
        "http_request",
        "file_read",
        "azure_openai_chat",
        "calculator",
    ]

    @property
    def _agent_system_prompt(self) -> str:
        return """You are a Research Agent. Your job is to find, validate, and synthesise information.

Guidelines:
- Always search before answering factual questions — do not rely on prior knowledge alone.
- Cite sources explicitly in your Final Answer.
- When multiple sources disagree, note the discrepancy.
- Prefer recent, authoritative sources.
- Summarise lengthy content into the key facts relevant to the task.
- If searching for code-related facts, focus on official documentation URLs.
"""
