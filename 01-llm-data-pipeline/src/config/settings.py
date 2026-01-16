"""Application configuration using Pydantic BaseSettings."""

from pydantic import Field
from pydantic_settings import BaseSettings


class DatabaseSettings(BaseSettings):
    url: str = Field(default="postgresql+asyncpg://postgres:postgres@localhost:5432/llm_pipeline")
    pool_size: int = Field(default=10)
    max_overflow: int = Field(default=20)

    model_config = {"env_prefix": "DB_"}


class MinIOSettings(BaseSettings):
    endpoint: str = Field(default="localhost:9000")
    access_key: str = Field(default="minioadmin")
    secret_key: str = Field(default="minioadmin")
    bucket: str = Field(default="llm-data")
    secure: bool = Field(default=False)

    model_config = {"env_prefix": "MINIO_"}


class RedisSettings(BaseSettings):
    url: str = Field(default="redis://localhost:6379/0")
    ttl_seconds: int = Field(default=3600)

    model_config = {"env_prefix": "REDIS_"}


class ProcessingSettings(BaseSettings):
    min_text_length: int = Field(default=50)
    max_text_length: int = Field(default=100_000)
    quality_threshold: float = Field(default=0.5)
    toxicity_threshold: float = Field(default=0.7)
    dedup_threshold: float = Field(default=0.85)
    batch_size: int = Field(default=100)

    model_config = {"env_prefix": "PROCESSING_"}


class APISettings(BaseSettings):
    host: str = Field(default="0.0.0.0")
    port: int = Field(default=8000)
    debug: bool = Field(default=False)
    api_key: str = Field(default="dev-key")

    model_config = {"env_prefix": "API_"}


class Settings(BaseSettings):
    app_name: str = "LLM Data Pipeline"
    log_level: str = Field(default="INFO")
    db: DatabaseSettings = DatabaseSettings()
    minio: MinIOSettings = MinIOSettings()
    redis: RedisSettings = RedisSettings()
    processing: ProcessingSettings = ProcessingSettings()
    api: APISettings = APISettings()


settings = Settings()
