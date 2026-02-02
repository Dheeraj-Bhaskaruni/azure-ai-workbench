"""Application settings using Pydantic BaseSettings."""

from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Optional

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings


class QuantizationMethod(str, Enum):
    GPTQ = "gptq"
    AWQ = "awq"
    GGUF = "gguf"
    DYNAMIC = "dynamic"


class QuantizationBits(int, Enum):
    FOUR = 4
    EIGHT = 8


class GGUFQuantType(str, Enum):
    Q4_0 = "Q4_0"
    Q4_K_M = "Q4_K_M"
    Q5_K_M = "Q5_K_M"
    Q8_0 = "Q8_0"


class ServingBackend(str, Enum):
    PYTORCH = "pytorch"
    ONNX = "onnx"
    VLLM = "vllm"


class ModelSettings(BaseSettings):
    """Settings for the base model."""

    model_name_or_path: str = Field(
        default="Qwen/Qwen2.5-0.5B",
        description="HuggingFace model name or local path",
    )
    revision: str = Field(default="main", description="Model revision / branch")
    trust_remote_code: bool = Field(default=False, description="Trust remote code")
    torch_dtype: str = Field(default="float32", description="Model dtype")
    device_map: str = Field(default="auto", description="Device map strategy")
    max_model_len: int = Field(default=4096, description="Maximum sequence length")
    cache_dir: Optional[Path] = Field(default=None, description="Model cache directory")

    model_config = {"env_prefix": "MODEL_"}


class QuantizationSettings(BaseSettings):
    """Settings for model quantization."""

    method: QuantizationMethod = Field(
        default=QuantizationMethod.GPTQ, description="Quantization method"
    )
    bits: QuantizationBits = Field(
        default=QuantizationBits.FOUR, description="Quantization bits"
    )
    group_size: int = Field(default=128, description="GPTQ/AWQ group size")
    desc_act: bool = Field(
        default=True, description="GPTQ descending activation order"
    )
    sym: bool = Field(default=True, description="Symmetric quantization")
    calibration_dataset: str = Field(
        default="wikitext", description="Calibration dataset name"
    )
    calibration_samples: int = Field(
        default=128, description="Number of calibration samples"
    )
    calibration_seq_len: int = Field(
        default=2048, description="Calibration sequence length"
    )
    gguf_quant_type: GGUFQuantType = Field(
        default=GGUFQuantType.Q4_K_M, description="GGUF quantization type"
    )
    output_dir: Path = Field(
        default=Path("./quantized_models"), description="Output directory"
    )

    model_config = {"env_prefix": "QUANT_"}


class ServingSettings(BaseSettings):
    """Settings for the serving layer."""

    backend: ServingBackend = Field(
        default=ServingBackend.PYTORCH, description="Inference backend"
    )
    host: str = Field(default="0.0.0.0", description="Server host")
    port: int = Field(default=8000, description="Server port")
    workers: int = Field(default=1, description="Number of workers")
    max_batch_size: int = Field(default=32, description="Maximum batch size")
    batch_timeout_ms: float = Field(
        default=50.0, description="Batch collection timeout in ms"
    )
    max_concurrent_requests: int = Field(
        default=256, description="Max concurrent requests"
    )
    request_timeout_s: float = Field(
        default=300.0, description="Request timeout in seconds"
    )
    stream_chunk_size: int = Field(
        default=1, description="Number of tokens per SSE chunk"
    )
    cors_origins: list[str] = Field(
        default=["*"], description="Allowed CORS origins"
    )
    api_key: Optional[str] = Field(default=None, description="API key for auth")
    ssl_certfile: Optional[str] = Field(default=None, description="SSL cert path")
    ssl_keyfile: Optional[str] = Field(default=None, description="SSL key path")

    model_config = {"env_prefix": "SERVING_"}

    @field_validator("port")
    @classmethod
    def validate_port(cls, v: int) -> int:
        if not 1 <= v <= 65535:
            raise ValueError("Port must be between 1 and 65535")
        return v


class MonitoringSettings(BaseSettings):
    """Settings for monitoring and observability."""

    enable_metrics: bool = Field(default=True, description="Enable Prometheus metrics")
    metrics_port: int = Field(default=9090, description="Prometheus metrics port")
    enable_tracing: bool = Field(default=False, description="Enable distributed tracing")
    log_level: str = Field(default="INFO", description="Logging level")
    log_format: str = Field(default="json", description="Log format: json or console")
    alert_webhook_url: Optional[str] = Field(
        default=None, description="Alert webhook URL"
    )
    alert_cooldown_seconds: int = Field(
        default=300, description="Alert cooldown period"
    )
    latency_p99_threshold_ms: float = Field(
        default=500.0, description="P99 latency alert threshold"
    )
    error_rate_threshold: float = Field(
        default=0.05, description="Error rate alert threshold (fraction)"
    )
    gpu_memory_threshold: float = Field(
        default=0.90, description="GPU memory usage alert threshold"
    )

    model_config = {"env_prefix": "MONITORING_"}


class ScalingSettings(BaseSettings):
    """Settings for autoscaling."""

    min_replicas: int = Field(default=1, description="Minimum replicas")
    max_replicas: int = Field(default=10, description="Maximum replicas")
    target_gpu_utilization: float = Field(
        default=0.75, description="Target GPU utilization"
    )
    target_requests_per_second: float = Field(
        default=100.0, description="Target RPS per replica"
    )
    scale_up_cooldown_s: int = Field(
        default=60, description="Scale up cooldown seconds"
    )
    scale_down_cooldown_s: int = Field(
        default=300, description="Scale down cooldown seconds"
    )
    health_check_interval_s: int = Field(
        default=10, description="Health check interval seconds"
    )
    load_balancer_algorithm: str = Field(
        default="least_connections", description="Load balancer algorithm"
    )

    model_config = {"env_prefix": "SCALING_"}


class OnnxExportSettings(BaseSettings):
    """Settings for ONNX export."""

    opset_version: int = Field(default=17, description="ONNX opset version")
    optimize: bool = Field(default=True, description="Apply ONNX optimizations")
    fp16: bool = Field(default=True, description="Convert to FP16")
    output_dir: Path = Field(
        default=Path("./onnx_models"), description="ONNX output directory"
    )

    model_config = {"env_prefix": "ONNX_"}


class Settings(BaseSettings):
    """Root application settings aggregating all sub-settings."""

    model: ModelSettings = Field(default_factory=ModelSettings)
    quantization: QuantizationSettings = Field(default_factory=QuantizationSettings)
    serving: ServingSettings = Field(default_factory=ServingSettings)
    monitoring: MonitoringSettings = Field(default_factory=MonitoringSettings)
    scaling: ScalingSettings = Field(default_factory=ScalingSettings)
    onnx_export: OnnxExportSettings = Field(default_factory=OnnxExportSettings)

    model_config = {"env_prefix": "APP_", "env_file": ".env", "env_nested_delimiter": "__"}


def get_settings() -> Settings:
    """Create and return application settings."""
    return Settings()
