"""
Generate Kubernetes manifests for model serving and platform components.
"""
from __future__ import annotations

from typing import Any

import yaml


def generate_model_deployment(
    model_name: str,
    model_version: str,
    image: str,
    replicas: int = 2,
    namespace: str = "mlops",
    cpu_request: str = "500m",
    cpu_limit: str = "2000m",
    memory_request: str = "512Mi",
    memory_limit: str = "2Gi",
    gpu_count: int = 0,
    port: int = 8080,
    env_vars: dict[str, str] | None = None,
) -> str:
    """Generate a Kubernetes Deployment for a model."""
    labels = {
        "app": model_name,
        "version": model_version,
        "component": "model-serving",
        "managed-by": "mlops-platform",
    }

    container: dict[str, Any] = {
        "name": model_name,
        "image": image,
        "ports": [{"containerPort": port, "name": "http"}],
        "resources": {
            "requests": {"cpu": cpu_request, "memory": memory_request},
            "limits": {"cpu": cpu_limit, "memory": memory_limit},
        },
        "livenessProbe": {
            "httpGet": {"path": "/health", "port": port},
            "initialDelaySeconds": 30,
            "periodSeconds": 10,
            "failureThreshold": 3,
        },
        "readinessProbe": {
            "httpGet": {"path": "/ready", "port": port},
            "initialDelaySeconds": 10,
            "periodSeconds": 5,
        },
        "env": [
            {"name": "MODEL_NAME", "value": model_name},
            {"name": "MODEL_VERSION", "value": model_version},
        ],
    }

    if gpu_count > 0:
        container["resources"]["limits"]["nvidia.com/gpu"] = gpu_count

    if env_vars:
        for k, v in env_vars.items():
            container["env"].append({"name": k, "value": v})

    deployment: dict[str, Any] = {
        "apiVersion": "apps/v1",
        "kind": "Deployment",
        "metadata": {
            "name": f"{model_name}-{model_version.replace('.', '-')}",
            "namespace": namespace,
            "labels": labels,
        },
        "spec": {
            "replicas": replicas,
            "selector": {"matchLabels": {"app": model_name, "version": model_version}},
            "template": {
                "metadata": {"labels": labels},
                "spec": {
                    "containers": [container],
                    "terminationGracePeriodSeconds": 30,
                },
            },
            "strategy": {
                "type": "RollingUpdate",
                "rollingUpdate": {"maxSurge": 1, "maxUnavailable": 0},
            },
        },
    }

    if gpu_count > 0:
        deployment["spec"]["template"]["spec"]["tolerations"] = [
            {"key": "nvidia.com/gpu", "operator": "Exists", "effect": "NoSchedule"}
        ]

    return yaml.dump(deployment, default_flow_style=False, sort_keys=False)


def generate_service(
    model_name: str,
    model_version: str,
    namespace: str = "mlops",
    port: int = 8080,
    service_type: str = "ClusterIP",
) -> str:
    """Generate a Kubernetes Service for a model."""
    service = {
        "apiVersion": "v1",
        "kind": "Service",
        "metadata": {
            "name": model_name,
            "namespace": namespace,
            "labels": {"app": model_name, "component": "model-serving"},
        },
        "spec": {
            "type": service_type,
            "selector": {"app": model_name, "version": model_version},
            "ports": [
                {"port": 80, "targetPort": port, "protocol": "TCP", "name": "http"},
            ],
        },
    }
    return yaml.dump(service, default_flow_style=False, sort_keys=False)


def generate_hpa(
    model_name: str,
    namespace: str = "mlops",
    min_replicas: int = 2,
    max_replicas: int = 10,
    target_cpu: int = 70,
    target_memory: int = 80,
) -> str:
    """Generate HorizontalPodAutoscaler."""
    hpa = {
        "apiVersion": "autoscaling/v2",
        "kind": "HorizontalPodAutoscaler",
        "metadata": {"name": f"{model_name}-hpa", "namespace": namespace},
        "spec": {
            "scaleTargetRef": {
                "apiVersion": "apps/v1",
                "kind": "Deployment",
                "name": model_name,
            },
            "minReplicas": min_replicas,
            "maxReplicas": max_replicas,
            "metrics": [
                {
                    "type": "Resource",
                    "resource": {
                        "name": "cpu",
                        "target": {"type": "Utilization", "averageUtilization": target_cpu},
                    },
                },
                {
                    "type": "Resource",
                    "resource": {
                        "name": "memory",
                        "target": {"type": "Utilization", "averageUtilization": target_memory},
                    },
                },
            ],
        },
    }
    return yaml.dump(hpa, default_flow_style=False, sort_keys=False)


def generate_ingress(
    model_name: str,
    namespace: str = "mlops",
    host: str = "",
    tls_enabled: bool = True,
) -> str:
    """Generate Kubernetes Ingress."""
    host = host or f"{model_name}.mlops.example.com"
    ingress: dict[str, Any] = {
        "apiVersion": "networking.k8s.io/v1",
        "kind": "Ingress",
        "metadata": {
            "name": f"{model_name}-ingress",
            "namespace": namespace,
            "annotations": {
                "nginx.ingress.kubernetes.io/rewrite-target": "/",
                "nginx.ingress.kubernetes.io/proxy-body-size": "100m",
            },
        },
        "spec": {
            "ingressClassName": "nginx",
            "rules": [
                {
                    "host": host,
                    "http": {
                        "paths": [
                            {
                                "path": "/",
                                "pathType": "Prefix",
                                "backend": {
                                    "service": {
                                        "name": model_name,
                                        "port": {"number": 80},
                                    }
                                },
                            }
                        ]
                    },
                }
            ],
        },
    }

    if tls_enabled:
        ingress["spec"]["tls"] = [
            {"hosts": [host], "secretName": f"{model_name}-tls"}
        ]

    return yaml.dump(ingress, default_flow_style=False, sort_keys=False)


def generate_namespace(namespace: str = "mlops") -> str:
    """Generate namespace manifest."""
    ns = {
        "apiVersion": "v1",
        "kind": "Namespace",
        "metadata": {
            "name": namespace,
            "labels": {"name": namespace, "managed-by": "mlops-platform"},
        },
    }
    return yaml.dump(ns, default_flow_style=False, sort_keys=False)


def generate_full_manifest(
    model_name: str,
    model_version: str,
    image: str,
    namespace: str = "mlops",
    replicas: int = 2,
    gpu_count: int = 0,
) -> str:
    """Generate a complete set of K8s manifests for a model deployment."""
    parts = [
        generate_namespace(namespace),
        generate_model_deployment(model_name, model_version, image, replicas=replicas, namespace=namespace, gpu_count=gpu_count),
        generate_service(model_name, model_version, namespace=namespace),
        generate_hpa(model_name, namespace=namespace),
        generate_ingress(model_name, namespace=namespace),
    ]
    return "---\n".join(parts)
