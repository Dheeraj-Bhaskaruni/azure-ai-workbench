"""Prompt template registry with A/B testing support."""

from __future__ import annotations

import random
from typing import Any, Optional

from src.config.logging_config import get_logger
from src.generation.prompt_manager import PromptManager, PromptTemplate

logger = get_logger(__name__)


class ABTestConfig:
    """Configuration for an A/B test between two template versions."""

    def __init__(
        self,
        template_name: str,
        version_a: str,
        version_b: str,
        traffic_split: float = 0.5,
        test_id: Optional[str] = None,
    ) -> None:
        """Initialize A/B test configuration.

        Args:
            template_name: Name of the template being tested.
            version_a: Version string for variant A.
            version_b: Version string for variant B.
            traffic_split: Fraction of traffic sent to version A (0.0 to 1.0).
            test_id: Optional identifier for the test.
        """
        self.template_name = template_name
        self.version_a = version_a
        self.version_b = version_b
        self.traffic_split = traffic_split
        self.test_id = test_id or f"{template_name}_{version_a}_vs_{version_b}"


class TemplateRegistry:
    """Registry for prompt templates with A/B test routing."""

    def __init__(self, prompt_manager: PromptManager) -> None:
        """Initialize the registry.

        Args:
            prompt_manager: The underlying prompt manager.
        """
        self._manager = prompt_manager
        self._ab_tests: dict[str, ABTestConfig] = {}

    def register_ab_test(self, config: ABTestConfig) -> None:
        """Register an A/B test for a template.

        Args:
            config: A/B test configuration.
        """
        self._ab_tests[config.template_name] = config
        logger.info(
            "ab_test_registered",
            test_id=config.test_id,
            template=config.template_name,
            versions=f"{config.version_a} vs {config.version_b}",
            split=config.traffic_split,
        )

    def remove_ab_test(self, template_name: str) -> None:
        """Remove an active A/B test.

        Args:
            template_name: Template name whose test to remove.
        """
        if template_name in self._ab_tests:
            del self._ab_tests[template_name]
            logger.info("ab_test_removed", template=template_name)

    def get_template(
        self,
        name: str,
        version: Optional[str] = None,
        session_id: Optional[str] = None,
    ) -> tuple[PromptTemplate, dict[str, Any]]:
        """Retrieve a template, routing through A/B tests if active.

        Args:
            name: Template name.
            version: Explicit version override (bypasses A/B test).
            session_id: Optional session ID for deterministic routing.

        Returns:
            Tuple of (template, metadata) where metadata includes routing info.
        """
        metadata: dict[str, Any] = {"ab_test": None, "variant": None}

        if version:
            return self._manager.get(name, version), metadata

        if name in self._ab_tests:
            config = self._ab_tests[name]
            # Deterministic routing based on session_id if provided
            if session_id:
                # Use hash for consistent routing
                hash_val = hash(f"{config.test_id}:{session_id}") % 100
                use_a = hash_val < int(config.traffic_split * 100)
            else:
                use_a = random.random() < config.traffic_split

            selected_version = config.version_a if use_a else config.version_b
            variant = "A" if use_a else "B"

            metadata["ab_test"] = config.test_id
            metadata["variant"] = variant
            metadata["version"] = selected_version

            logger.info(
                "ab_test_routed",
                test_id=config.test_id,
                variant=variant,
                version=selected_version,
                session_id=session_id,
            )
            return self._manager.get(name, selected_version), metadata

        return self._manager.get(name), metadata

    def list_ab_tests(self) -> list[dict[str, Any]]:
        """List all active A/B tests.

        Returns:
            List of dicts with test metadata.
        """
        return [
            {
                "test_id": config.test_id,
                "template_name": config.template_name,
                "version_a": config.version_a,
                "version_b": config.version_b,
                "traffic_split": config.traffic_split,
            }
            for config in self._ab_tests.values()
        ]

    def list_templates(self) -> list[dict[str, Any]]:
        """List all registered templates.

        Returns:
            Template metadata from the underlying prompt manager.
        """
        return self._manager.list_templates()
