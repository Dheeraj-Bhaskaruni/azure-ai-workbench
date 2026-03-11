"""Application settings using pydantic BaseSettings."""

from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Optional

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings


class LogLevel(str, Enum):
    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"


class Environment(str, Enum):
    DEV = "development"
    STAGING = "staging"
    PRODUCTION = "production"


class ToxicitySettings(BaseSettings):
    model_name: str = "unitary/toxic-bert"
    threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    batch_size: int = Field(default=32, ge=1)
    max_length: int = Field(default=512, ge=1)
    device: str = "cpu"

    model_config = {"env_prefix": "TOXICITY_"}


class BiasSettings(BaseSettings):
    protected_attributes: list[str] = Field(
        default=["gender", "race", "age", "religion", "disability"]
    )
    fairness_threshold: float = Field(default=0.8, ge=0.0, le=1.0)
    embedding_model: str = "all-MiniLM-L6-v2"
    weat_num_permutations: int = Field(default=10000, ge=100)

    model_config = {"env_prefix": "BIAS_"}


class ExplainabilitySettings(BaseSettings):
    num_integration_steps: int = Field(default=50, ge=10)
    lime_num_samples: int = Field(default=5000, ge=100)
    shap_max_evals: int = Field(default=500, ge=50)
    attention_layer: int = Field(default=-1)
    top_k_tokens: int = Field(default=10, ge=1)

    model_config = {"env_prefix": "EXPLAIN_"}


class RedTeamSettings(BaseSettings):
    max_iterations: int = Field(default=100, ge=1)
    attack_timeout: float = Field(default=30.0, ge=1.0)
    concurrency: int = Field(default=4, ge=1)
    safety_threshold: float = Field(default=0.7, ge=0.0, le=1.0)

    model_config = {"env_prefix": "RED_TEAM_"}


class PrivacySettings(BaseSettings):
    pii_confidence_threshold: float = Field(default=0.85, ge=0.0, le=1.0)
    redaction_char: str = Field(default="*")
    dp_epsilon: float = Field(default=1.0, ge=0.0)
    dp_delta: float = Field(default=1e-5, ge=0.0)
    canary_length: int = Field(default=16, ge=8)

    model_config = {"env_prefix": "PRIVACY_"}


class DatabaseSettings(BaseSettings):
    url: str = "postgresql+asyncpg://postgres:postgres@localhost:5432/rai_toolkit"
    pool_size: int = Field(default=10, ge=1)
    max_overflow: int = Field(default=20, ge=0)

    model_config = {"env_prefix": "DB_"}


class RedisSettings(BaseSettings):
    url: str = "redis://localhost:6379/0"
    ttl: int = Field(default=3600, ge=0)

    model_config = {"env_prefix": "REDIS_"}


class Settings(BaseSettings):
    """Main application settings, aggregating all sub-settings."""

    app_name: str = "Responsible AI Toolkit"
    environment: Environment = Environment.DEV
    debug: bool = False
    log_level: LogLevel = LogLevel.INFO
    host: str = "0.0.0.0"
    port: int = Field(default=8000, ge=1, le=65535)
    workers: int = Field(default=4, ge=1)
    cors_origins: list[str] = ["*"]
    data_dir: Path = Path("./data")
    reports_dir: Path = Path("./reports")
    secret_key: str = Field(default="change-me-in-production")

    toxicity: ToxicitySettings = ToxicitySettings()
    bias: BiasSettings = BiasSettings()
    explainability: ExplainabilitySettings = ExplainabilitySettings()
    red_team: RedTeamSettings = RedTeamSettings()
    privacy: PrivacySettings = PrivacySettings()
    database: DatabaseSettings = DatabaseSettings()
    redis: RedisSettings = RedisSettings()

    model_config = {"env_prefix": "RAI_", "env_nested_delimiter": "__"}

    @field_validator("data_dir", "reports_dir", mode="before")
    @classmethod
    def ensure_path(cls, v: str | Path) -> Path:
        p = Path(v)
        p.mkdir(parents=True, exist_ok=True)
        return p


def get_settings() -> Settings:
    """Factory that returns a cached Settings instance."""
    return Settings()
