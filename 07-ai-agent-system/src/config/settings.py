"""Application settings using Pydantic BaseSettings."""

from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Environment(str, Enum):
    DEVELOPMENT = "development"
    STAGING = "staging"
    PRODUCTION = "production"


class Settings(BaseSettings):
    """Central application configuration loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── General ──────────────────────────────────────────────────────────
    app_name: str = "AI Agent System"
    app_version: str = "0.1.0"
    debug: bool = False
    log_level: str = "INFO"
    environment: Environment = Environment.DEVELOPMENT

    # ── API ───────────────────────────────────────────────────────────────
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_key: Optional[SecretStr] = None
    rate_limit_requests: int = 60
    rate_limit_window: int = 60
    cors_origins: list[str] = Field(default_factory=lambda: ["*"])

    # ── Azure OpenAI ──────────────────────────────────────────────────────
    azure_openai_endpoint: Optional[str] = None
    azure_openai_api_key: Optional[SecretStr] = None
    azure_openai_api_version: str = "2024-12-01-preview"
    azure_openai_deployment: str = "gpt-4o"
    azure_openai_embedding_deployment: str = "text-embedding-3-large"
    openai_max_tokens: int = 4096
    openai_temperature: float = 0.1

    # ── Azure Cosmos DB ───────────────────────────────────────────────────
    cosmos_endpoint: Optional[str] = None
    cosmos_key: Optional[SecretStr] = None
    cosmos_database: str = "agent_memory"
    cosmos_episodic_container: str = "episodic_memory"
    cosmos_semantic_container: str = "semantic_memory"

    # ── Azure Blob Storage ────────────────────────────────────────────────
    azure_storage_connection_string: Optional[SecretStr] = None
    azure_storage_container: str = "agent-artifacts"

    # ── Azure Functions ───────────────────────────────────────────────────
    azure_functions_base_url: Optional[str] = None
    azure_functions_key: Optional[SecretStr] = None

    # ── Agent Settings ────────────────────────────────────────────────────
    max_react_iterations: int = 15
    agent_timeout_seconds: int = 120
    max_parallel_tasks: int = 5
    working_memory_max_tokens: int = 8000

    # ── Code Executor Sandbox ─────────────────────────────────────────────
    code_executor_timeout: int = 30
    code_executor_max_output_bytes: int = 65536

    @property
    def is_production(self) -> bool:
        return self.environment == Environment.PRODUCTION

    @property
    def azure_configured(self) -> bool:
        """True when Azure OpenAI credentials are present."""
        return bool(self.azure_openai_endpoint and self.azure_openai_api_key)

    @property
    def cosmos_configured(self) -> bool:
        return bool(self.cosmos_endpoint and self.cosmos_key)


_settings: Optional[Settings] = None


def get_settings() -> Settings:
    """Return a cached Settings instance."""
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings


def reset_settings() -> None:
    """Reset cached settings (useful in tests)."""
    global _settings
    _settings = None
