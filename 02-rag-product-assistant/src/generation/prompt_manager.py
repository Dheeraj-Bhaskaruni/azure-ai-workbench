"""Prompt template management with YAML loading and Jinja2 rendering."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import yaml
from jinja2 import BaseLoader, Environment, TemplateNotFound

from src.config.logging_config import get_logger

logger = get_logger(__name__)


class PromptTemplate:
    """A single prompt template loaded from a YAML definition."""

    def __init__(
        self,
        name: str,
        version: str,
        system_prompt: str,
        user_prompt: str,
        description: str = "",
        variables: Optional[list[str]] = None,
    ) -> None:
        self.name = name
        self.version = version
        self.system_prompt = system_prompt
        self.user_prompt = user_prompt
        self.description = description
        self.variables = variables or []
        self._env = Environment(loader=BaseLoader(), autoescape=False)

    def render_system(self, **kwargs: Any) -> str:
        """Render the system prompt with the given variables."""
        template = self._env.from_string(self.system_prompt)
        return template.render(**kwargs)

    def render_user(self, **kwargs: Any) -> str:
        """Render the user prompt with the given variables."""
        template = self._env.from_string(self.user_prompt)
        return template.render(**kwargs)

    def render(self, **kwargs: Any) -> dict[str, str]:
        """Render both prompts.

        Returns:
            Dict with 'system' and 'user' keys.
        """
        return {
            "system": self.render_system(**kwargs),
            "user": self.render_user(**kwargs),
        }


class PromptManager:
    """Loads and manages prompt templates from YAML files on disk."""

    def __init__(self, templates_dir: str = "src/prompts/templates") -> None:
        """Initialize the manager.

        Args:
            templates_dir: Path to the directory containing YAML template files.
        """
        self._templates_dir = Path(templates_dir)
        self._templates: dict[str, dict[str, PromptTemplate]] = {}  # name -> {version -> template}
        self._load_all()

    def _load_all(self) -> None:
        """Scan the templates directory and load all YAML files."""
        if not self._templates_dir.is_dir():
            logger.warning("templates_dir_not_found", path=str(self._templates_dir))
            return

        for yaml_path in sorted(self._templates_dir.glob("*.yaml")):
            try:
                self._load_template(yaml_path)
            except Exception:
                logger.exception("template_load_failed", path=str(yaml_path))

    def _load_template(self, path: Path) -> None:
        """Load a single template from a YAML file."""
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)

        if not data:
            return

        name = data.get("name", path.stem)
        version = str(data.get("version", "1.0"))
        system_prompt = data.get("system_prompt", "")
        user_prompt = data.get("user_prompt", "")
        description = data.get("description", "")
        variables = data.get("variables", [])

        template = PromptTemplate(
            name=name,
            version=version,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            description=description,
            variables=variables,
        )

        if name not in self._templates:
            self._templates[name] = {}
        self._templates[name][version] = template

        logger.info("template_loaded", name=name, version=version)

    def get(self, name: str, version: Optional[str] = None) -> PromptTemplate:
        """Retrieve a prompt template by name and optional version.

        Args:
            name: Template name.
            version: Specific version string; if None, returns the latest.

        Returns:
            The matching PromptTemplate.

        Raises:
            TemplateNotFound: If the template or version doesn't exist.
        """
        if name not in self._templates:
            raise TemplateNotFound(name)

        versions = self._templates[name]
        if version:
            if version not in versions:
                raise TemplateNotFound(f"{name} v{version}")
            return versions[version]

        # Return latest version (lexicographic sort)
        latest = sorted(versions.keys())[-1]
        return versions[latest]

    def list_templates(self) -> list[dict[str, Any]]:
        """List all available templates and their versions.

        Returns:
            List of dicts with template metadata.
        """
        result: list[dict[str, Any]] = []
        for name, versions in self._templates.items():
            for version, tpl in versions.items():
                result.append({
                    "name": name,
                    "version": version,
                    "description": tpl.description,
                    "variables": tpl.variables,
                })
        return result

    def register(self, template: PromptTemplate) -> None:
        """Register a template programmatically.

        Args:
            template: PromptTemplate to register.
        """
        if template.name not in self._templates:
            self._templates[template.name] = {}
        self._templates[template.name][template.version] = template
        logger.info("template_registered", name=template.name, version=template.version)
