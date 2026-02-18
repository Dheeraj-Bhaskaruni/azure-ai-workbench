"""
Estimate GPU, CPU, and memory requirements for model serving.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class ResourceEstimate:
    """Estimated resource requirements for model serving."""
    cpu_cores: float
    memory_gb: float
    gpu_count: int = 0
    gpu_type: str = ""
    gpu_memory_gb: float = 0.0
    storage_gb: float = 10.0
    replicas: int = 2
    estimated_cost_per_hour: float = 0.0
    notes: list[str] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def total_cpu(self) -> float:
        return self.cpu_cores * self.replicas

    @property
    def total_memory_gb(self) -> float:
        return self.memory_gb * self.replicas

    @property
    def total_gpu(self) -> int:
        return self.gpu_count * self.replicas


# Model framework resource profiles
FRAMEWORK_PROFILES: dict[str, dict[str, Any]] = {
    "sklearn": {
        "cpu_base": 0.5,
        "memory_base_gb": 0.5,
        "gpu_capable": False,
        "memory_per_mb_model": 2.0,
    },
    "xgboost": {
        "cpu_base": 1.0,
        "memory_base_gb": 1.0,
        "gpu_capable": True,
        "memory_per_mb_model": 3.0,
    },
    "pytorch": {
        "cpu_base": 2.0,
        "memory_base_gb": 2.0,
        "gpu_capable": True,
        "memory_per_mb_model": 4.0,
    },
    "tensorflow": {
        "cpu_base": 2.0,
        "memory_base_gb": 2.0,
        "gpu_capable": True,
        "memory_per_mb_model": 4.0,
    },
    "onnx": {
        "cpu_base": 1.0,
        "memory_base_gb": 1.0,
        "gpu_capable": True,
        "memory_per_mb_model": 2.5,
    },
    "transformers": {
        "cpu_base": 4.0,
        "memory_base_gb": 8.0,
        "gpu_capable": True,
        "memory_per_mb_model": 5.0,
    },
    "llm": {
        "cpu_base": 4.0,
        "memory_base_gb": 16.0,
        "gpu_capable": True,
        "memory_per_mb_model": 6.0,
    },
}

GPU_TYPES: dict[str, dict[str, Any]] = {
    "t4": {"memory_gb": 16, "cost_per_hour": 0.526, "compute_capability": "7.5"},
    "a10g": {"memory_gb": 24, "cost_per_hour": 1.006, "compute_capability": "8.6"},
    "v100": {"memory_gb": 16, "cost_per_hour": 3.06, "compute_capability": "7.0"},
    "a100": {"memory_gb": 80, "cost_per_hour": 4.10, "compute_capability": "8.0"},
    "h100": {"memory_gb": 80, "cost_per_hour": 8.00, "compute_capability": "9.0"},
}

INSTANCE_COSTS: dict[str, float] = {
    "cpu_per_core_hour": 0.05,
    "memory_per_gb_hour": 0.01,
    "storage_per_gb_month": 0.10,
}


class ResourceEstimator:
    """
    Estimates compute resources needed for model serving
    based on model size, framework, and expected load.
    """

    def estimate(
        self,
        model_size_mb: float,
        framework: str = "pytorch",
        expected_rps: float = 100.0,
        latency_target_ms: float = 100.0,
        batch_size: int = 1,
        use_gpu: bool = False,
        gpu_type: str = "t4",
    ) -> ResourceEstimate:
        """
        Estimate resource requirements.

        Args:
            model_size_mb: Model file size in megabytes.
            framework: ML framework (sklearn, pytorch, tensorflow, etc.).
            expected_rps: Expected requests per second.
            latency_target_ms: Target latency in milliseconds.
            batch_size: Inference batch size.
            use_gpu: Whether to use GPU.
            gpu_type: GPU type (t4, a10g, v100, a100, h100).
        """
        profile = FRAMEWORK_PROFILES.get(framework, FRAMEWORK_PROFILES["pytorch"])
        notes: list[str] = []

        # Base resources
        cpu_cores = profile["cpu_base"]
        memory_gb = profile["memory_base_gb"]

        # Scale memory based on model size
        model_memory_gb = (model_size_mb * profile["memory_per_mb_model"]) / 1024
        memory_gb += model_memory_gb

        # Scale for throughput
        # Rough heuristic: each core handles ~50-200 RPS depending on model complexity
        rps_per_core = 50 if framework in {"pytorch", "tensorflow", "transformers", "llm"} else 200
        throughput_cores = expected_rps / rps_per_core
        cpu_cores = max(cpu_cores, throughput_cores)

        # Scale for latency target
        if latency_target_ms < 50:
            cpu_cores *= 1.5
            notes.append("Aggressive latency target requires more CPU headroom")

        # Batch processing adjustments
        if batch_size > 1:
            memory_gb *= 1 + (batch_size - 1) * 0.3
            notes.append(f"Memory scaled for batch_size={batch_size}")

        # GPU estimation
        gpu_count = 0
        gpu_memory_gb = 0.0
        gpu_type_str = ""

        if use_gpu and profile["gpu_capable"]:
            gpu_info = GPU_TYPES.get(gpu_type, GPU_TYPES["t4"])
            gpu_memory_needed = model_memory_gb * 2  # Model + activations
            gpu_count = max(1, int(gpu_memory_needed / gpu_info["memory_gb"]) + 1)
            gpu_memory_gb = gpu_info["memory_gb"]
            gpu_type_str = gpu_type

            if model_size_mb > 10000:  # >10GB model
                notes.append("Large model may benefit from model parallelism across GPUs")
            if framework == "llm" and model_size_mb > 5000:
                gpu_count = max(gpu_count, 2)
                notes.append("LLM requires at least 2 GPUs for reasonable inference speed")
        elif use_gpu and not profile["gpu_capable"]:
            notes.append(f"Framework {framework} does not benefit from GPU; using CPU only")

        # Replica estimation
        replicas = max(2, int(expected_rps / (rps_per_core * cpu_cores)) + 1)
        if expected_rps > 1000:
            replicas = max(replicas, 4)
            notes.append("High-throughput workload: minimum 4 replicas recommended")

        # Storage
        storage_gb = max(10.0, model_size_mb / 1024 * 3)

        # Cost estimation
        cpu_cost = cpu_cores * replicas * INSTANCE_COSTS["cpu_per_core_hour"]
        mem_cost = memory_gb * replicas * INSTANCE_COSTS["memory_per_gb_hour"]
        gpu_cost = 0.0
        if gpu_count > 0:
            gpu_cost = gpu_count * replicas * GPU_TYPES.get(gpu_type, {}).get("cost_per_hour", 0)
        total_cost = cpu_cost + mem_cost + gpu_cost

        return ResourceEstimate(
            cpu_cores=round(cpu_cores, 1),
            memory_gb=round(memory_gb, 1),
            gpu_count=gpu_count,
            gpu_type=gpu_type_str,
            gpu_memory_gb=gpu_memory_gb,
            storage_gb=round(storage_gb, 1),
            replicas=replicas,
            estimated_cost_per_hour=round(total_cost, 2),
            notes=notes,
            details={
                "framework": framework,
                "model_size_mb": model_size_mb,
                "expected_rps": expected_rps,
                "latency_target_ms": latency_target_ms,
                "batch_size": batch_size,
                "cost_breakdown": {
                    "cpu_per_hour": round(cpu_cost, 2),
                    "memory_per_hour": round(mem_cost, 2),
                    "gpu_per_hour": round(gpu_cost, 2),
                },
            },
        )

    def recommend_gpu(self, model_size_mb: float, budget_per_hour: float = 10.0) -> str:
        """Recommend the best GPU type for the model within budget."""
        model_gb = model_size_mb / 1024
        for gpu_name in ["t4", "a10g", "v100", "a100", "h100"]:
            gpu = GPU_TYPES[gpu_name]
            if gpu["memory_gb"] >= model_gb * 2 and gpu["cost_per_hour"] <= budget_per_hour:
                return gpu_name
        return "a100"  # Default to A100 if nothing else fits

    def compare_configurations(
        self,
        model_size_mb: float,
        framework: str = "pytorch",
        expected_rps: float = 100.0,
    ) -> list[dict[str, Any]]:
        """Compare CPU-only vs different GPU configurations."""
        configs: list[dict[str, Any]] = []

        # CPU only
        cpu_est = self.estimate(model_size_mb, framework, expected_rps, use_gpu=False)
        configs.append({
            "config": "CPU Only",
            "cpu_cores": cpu_est.total_cpu,
            "memory_gb": cpu_est.total_memory_gb,
            "gpu": "none",
            "replicas": cpu_est.replicas,
            "cost_per_hour": cpu_est.estimated_cost_per_hour,
        })

        # GPU options
        for gpu_type in ["t4", "a10g", "a100"]:
            gpu_est = self.estimate(model_size_mb, framework, expected_rps, use_gpu=True, gpu_type=gpu_type)
            configs.append({
                "config": f"GPU ({gpu_type.upper()})",
                "cpu_cores": gpu_est.total_cpu,
                "memory_gb": gpu_est.total_memory_gb,
                "gpu": f"{gpu_est.total_gpu}x {gpu_type.upper()}",
                "replicas": gpu_est.replicas,
                "cost_per_hour": gpu_est.estimated_cost_per_hour,
            })

        return configs
