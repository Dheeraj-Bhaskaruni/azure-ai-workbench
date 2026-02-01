"""Tests for the prompt template manager."""

from __future__ import annotations

from typing import Any

import pytest
from jinja2 import TemplateNotFound

from src.generation.prompt_manager import PromptManager, PromptTemplate


@pytest.fixture
def templates_dir(tmp_path: Any) -> str:
    """Create a temp directory with test templates."""
    # QA template v1.0
    qa = tmp_path / "qa.yaml"
    qa.write_text(
        """name: qa
version: "1.0"
description: QA template version 1
variables:
  - query
  - context
system_prompt: |
  You are a helpful assistant. Use [n] citations.
user_prompt: |
  Context: {{ context }}
  Question: {{ query }}
"""
    )

    # QA template v2.0
    qa2 = tmp_path / "qa_v2.yaml"
    qa2.write_text(
        """name: qa
version: "2.0"
description: QA template version 2
variables:
  - query
  - context
system_prompt: |
  You are an expert product assistant. Cite sources.
user_prompt: |
  Retrieved context:
  {{ context }}

  User question: {{ query }}

  Provide a detailed answer with citations.
"""
    )

    # Summarize template
    summary = tmp_path / "summarize.yaml"
    summary.write_text(
        """name: summarize
version: "1.0"
description: Summarization template
variables:
  - context
system_prompt: |
  Summarize the following content concisely.
user_prompt: |
  {{ context }}
"""
    )

    return str(tmp_path)


@pytest.fixture
def manager(templates_dir: str) -> PromptManager:
    return PromptManager(templates_dir)


class TestPromptTemplate:
    def test_render_system(self) -> None:
        tpl = PromptTemplate(
            name="test", version="1.0",
            system_prompt="Hello {{ name }}",
            user_prompt="Query: {{ query }}",
        )
        result = tpl.render_system(name="World")
        assert result == "Hello World"

    def test_render_user(self) -> None:
        tpl = PromptTemplate(
            name="test", version="1.0",
            system_prompt="sys",
            user_prompt="Context: {{ context }}\nQ: {{ query }}",
        )
        result = tpl.render_user(context="some context", query="what?")
        assert "some context" in result
        assert "what?" in result

    def test_render_both(self) -> None:
        tpl = PromptTemplate(
            name="test", version="1.0",
            system_prompt="System: {{ role }}",
            user_prompt="User: {{ query }}",
        )
        result = tpl.render(role="assistant", query="hi")
        assert "system" in result
        assert "user" in result


class TestPromptManager:
    def test_load_templates(self, manager: PromptManager) -> None:
        templates = manager.list_templates()
        assert len(templates) >= 3
        names = {t["name"] for t in templates}
        assert "qa" in names
        assert "summarize" in names

    def test_get_latest_version(self, manager: PromptManager) -> None:
        tpl = manager.get("qa")
        assert tpl.version == "2.0"

    def test_get_specific_version(self, manager: PromptManager) -> None:
        tpl = manager.get("qa", version="1.0")
        assert tpl.version == "1.0"

    def test_get_nonexistent(self, manager: PromptManager) -> None:
        with pytest.raises(TemplateNotFound):
            manager.get("nonexistent")

    def test_get_nonexistent_version(self, manager: PromptManager) -> None:
        with pytest.raises(TemplateNotFound):
            manager.get("qa", version="99.0")

    def test_register_template(self, manager: PromptManager) -> None:
        tpl = PromptTemplate(
            name="custom", version="1.0",
            system_prompt="sys", user_prompt="user: {{ query }}",
        )
        manager.register(tpl)
        retrieved = manager.get("custom")
        assert retrieved.name == "custom"

    def test_render_qa_template(self, manager: PromptManager) -> None:
        tpl = manager.get("qa", version="1.0")
        rendered = tpl.render(query="What is X?", context="X is a product.")
        assert "What is X?" in rendered["user"]
        assert "X is a product." in rendered["user"]

    def test_nonexistent_dir(self, tmp_path: Any) -> None:
        mgr = PromptManager(str(tmp_path / "nonexistent"))
        assert len(mgr.list_templates()) == 0
