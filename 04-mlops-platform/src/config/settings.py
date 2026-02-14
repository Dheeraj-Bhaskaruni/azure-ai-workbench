"""
MLOps Platform configuration using Pydantic BaseSettings.
Loads from environment variables and .env files.
"""
from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Optional

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Environment(str, Enum):
    DEVELOPMENT = "development"
    STAGING = "staging"
    PRODUCTION = "production"


class DatabaseSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="DB_")

    url: str = "sqlite:///./mlops.db"
    pool_size: int = 5
    max_overflow: int = 10
    echo: bool = False


class MLflowSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="MLFLOW_")

    tracking_uri: str = "http://localhost:5000"
    artifact_root: str = "./mlflow-artifacts"
    experiment_name: str = "default"


class WandbSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="WANDB_")

    api_key: Optional[str] = None
    project: str = "mlops-platform"
    entity: Optional[str] = None


class MinIOSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="MINIO_")

    endpoint: str = "localhost:9000"
    access_key: str = "minioadmin"
    secret_key: str = "minioadmin"
    bucket: str = "mlops-models"
    secure: bool = False


class MonitoringSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="MONITORING_")

    drift_threshold: float = 0.05
    psi_threshold: float = 0.2
    performance_drop_threshold: float = 0.05
    check_interval_seconds: int = 300
    alert_cooldown_seconds: int = 3600
    prometheus_port: int = 9090


class AlertSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="ALERT_")

    slack_webhook_url: Optional[str] = None
    pagerduty_api_key: Optional[str] = None
    email_smtp_host: Optional[str] = None
    email_smtp_port: int = 587
    email_from: Optional[str] = None
    email_to: list[str] = Field(default_factory=list)


class DeploymentSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="DEPLOY_")

    strategy: str = "blue_green"  # blue_green, canary, shadow
    canary_initial_weight: float = 0.1
    canary_step_weight: float = 0.1
    canary_max_weight: float = 1.0
    health_check_interval: int = 30
    rollback_threshold: float = 0.1
    k8s_namespace: str = "mlops"


class FeatureStoreSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="FEATURE_STORE_")

    backend: str = "local"  # local, redis
    redis_url: str = "redis://localhost:6379/0"
    cache_ttl_seconds: int = 3600


class AzureMLSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="AZURE_ML_")

    enabled: bool = False
    subscription_id: str = ""
    resource_group: str = ""
    workspace_name: str = ""
    tenant_id: Optional[str] = None
    client_id: Optional[str] = None
    client_secret: Optional[str] = None
    default_compute: str = "cpu-cluster"
    default_vm_size: str = "Standard_DS3_v2"


class Settings(BaseSettings):
    """Root settings aggregating all sub-configurations."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )

    # General
    app_name: str = "MLOps Platform"
    environment: Environment = Environment.DEVELOPMENT
    debug: bool = False
    log_level: str = "INFO"
    secret_key: str = "change-me-in-production"

    # API
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_workers: int = 4
    cors_origins: list[str] = Field(default_factory=lambda: ["http://localhost:3000", "http://localhost:8501"])

    # Storage
    storage_backend: str = "local"  # local, minio, s3
    local_storage_path: str = "./storage"

    # Azure ML
    azure_ml_enabled: bool = False
    azure_ml_subscription_id: str = ""
    azure_ml_resource_group: str = ""
    azure_ml_workspace_name: str = ""
    azure_ml_tenant_id: Optional[str] = None
    azure_ml_client_id: Optional[str] = None
    azure_ml_client_secret: Optional[str] = None
    azure_ml_default_compute: str = "cpu-cluster"
    azure_ml_default_vm_size: str = "Standard_DS3_v2"

    # Sub-configs
    database: DatabaseSettings = Field(default_factory=DatabaseSettings)
    mlflow: MLflowSettings = Field(default_factory=MLflowSettings)
    wandb: WandbSettings = Field(default_factory=WandbSettings)
    minio: MinIOSettings = Field(default_factory=MinIOSettings)
    monitoring: MonitoringSettings = Field(default_factory=MonitoringSettings)
    alerts: AlertSettings = Field(default_factory=AlertSettings)
    deployment: DeploymentSettings = Field(default_factory=DeploymentSettings)
    feature_store: FeatureStoreSettings = Field(default_factory=FeatureStoreSettings)

    @field_validator("log_level")
    @classmethod
    def validate_log_level(cls, v: str) -> str:
        valid = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        upper = v.upper()
        if upper not in valid:
            raise ValueError(f"log_level must be one of {valid}")
        return upper

    @property
    def is_production(self) -> bool:
        return self.environment == Environment.PRODUCTION

    @property
    def storage_path(self) -> Path:
        p = Path(self.local_storage_path)
        p.mkdir(parents=True, exist_ok=True)
        return p


def get_settings() -> Settings:
    """Factory with basic caching via module-level singleton."""
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings


def reset_settings() -> None:
    """Reset cached settings (useful for testing)."""
    global _settings
    _settings = None


_settings: Optional[Settings] = None
