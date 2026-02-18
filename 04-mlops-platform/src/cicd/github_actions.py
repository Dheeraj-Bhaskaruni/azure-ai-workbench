"""
Generate GitHub Actions workflow YAML for model CI/CD.
"""
from __future__ import annotations

from typing import Any

import yaml


def generate_ci_workflow(
    model_name: str,
    python_version: str = "3.11",
    test_command: str = "pytest tests/ -v",
    lint_command: str = "ruff check src/",
    branches: list[str] | None = None,
    extra_steps: list[dict[str, Any]] | None = None,
) -> str:
    """Generate a GitHub Actions CI workflow for model validation and testing."""
    branches = branches or ["main", "develop"]

    workflow: dict[str, Any] = {
        "name": f"Model CI - {model_name}",
        "on": {
            "push": {"branches": branches},
            "pull_request": {"branches": branches},
        },
        "env": {
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONUNBUFFERED": "1",
        },
        "jobs": {
            "lint": {
                "runs-on": "ubuntu-latest",
                "steps": [
                    {"uses": "actions/checkout@v4"},
                    {
                        "name": "Set up Python",
                        "uses": "actions/setup-python@v5",
                        "with": {"python-version": python_version},
                    },
                    {
                        "name": "Install dependencies",
                        "run": "pip install -e '.[dev]'",
                    },
                    {
                        "name": "Lint",
                        "run": lint_command,
                    },
                ],
            },
            "test": {
                "runs-on": "ubuntu-latest",
                "needs": "lint",
                "steps": [
                    {"uses": "actions/checkout@v4"},
                    {
                        "name": "Set up Python",
                        "uses": "actions/setup-python@v5",
                        "with": {"python-version": python_version},
                    },
                    {
                        "name": "Install dependencies",
                        "run": "pip install -e '.[dev]'",
                    },
                    {
                        "name": "Run tests",
                        "run": test_command,
                    },
                    {
                        "name": "Upload coverage",
                        "if": "always()",
                        "uses": "actions/upload-artifact@v4",
                        "with": {
                            "name": "coverage-report",
                            "path": "htmlcov/",
                        },
                    },
                ],
            },
            "validate-model": {
                "runs-on": "ubuntu-latest",
                "needs": "test",
                "steps": [
                    {"uses": "actions/checkout@v4"},
                    {
                        "name": "Set up Python",
                        "uses": "actions/setup-python@v5",
                        "with": {"python-version": python_version},
                    },
                    {
                        "name": "Install dependencies",
                        "run": "pip install -e '.[dev]'",
                    },
                    {
                        "name": "Validate model format",
                        "run": f"python -m src.cicd.validators validate --model {model_name}",
                    },
                    {
                        "name": "Run model evaluation",
                        "run": f"python -m src.cicd.evaluator evaluate --model {model_name}",
                    },
                    {
                        "name": "Check for regressions",
                        "run": f"python -m src.cicd.evaluator check-regression --model {model_name}",
                    },
                ],
            },
        },
    }

    # Add extra steps to validate-model job
    if extra_steps:
        workflow["jobs"]["validate-model"]["steps"].extend(extra_steps)

    return yaml.dump(workflow, default_flow_style=False, sort_keys=False)


def generate_cd_workflow(
    model_name: str,
    python_version: str = "3.11",
    deployment_strategy: str = "blue_green",
    environments: list[str] | None = None,
    requires_approval: bool = True,
    registry_url: str = "ghcr.io",
    extra_steps: list[dict[str, Any]] | None = None,
) -> str:
    """Generate a GitHub Actions CD workflow for model deployment."""
    environments = environments or ["staging", "production"]

    workflow: dict[str, Any] = {
        "name": f"Model CD - {model_name}",
        "on": {
            "workflow_dispatch": {
                "inputs": {
                    "model_version": {
                        "description": "Model version to deploy",
                        "required": True,
                        "type": "string",
                    },
                    "environment": {
                        "description": "Target environment",
                        "required": True,
                        "type": "choice",
                        "options": environments,
                    },
                    "strategy": {
                        "description": "Deployment strategy",
                        "required": True,
                        "type": "choice",
                        "options": ["blue_green", "canary", "shadow"],
                        "default": deployment_strategy,
                    },
                },
            },
        },
        "env": {
            "MODEL_NAME": model_name,
            "REGISTRY_URL": registry_url,
        },
        "jobs": {},
    }

    # Build job
    workflow["jobs"]["build"] = {
        "runs-on": "ubuntu-latest",
        "outputs": {"image_tag": "${{ steps.meta.outputs.tags }}"},
        "steps": [
            {"uses": "actions/checkout@v4"},
            {
                "name": "Set up Docker Buildx",
                "uses": "docker/setup-buildx-action@v3",
            },
            {
                "name": "Log in to registry",
                "uses": "docker/login-action@v3",
                "with": {
                    "registry": registry_url,
                    "username": "${{ github.actor }}",
                    "password": "${{ secrets.GITHUB_TOKEN }}",
                },
            },
            {
                "name": "Extract metadata",
                "id": "meta",
                "uses": "docker/metadata-action@v5",
                "with": {
                    "images": f"{registry_url}/${{{{ github.repository }}}}/{model_name}",
                    "tags": "type=raw,value=${{ github.event.inputs.model_version }}",
                },
            },
            {
                "name": "Build and push",
                "uses": "docker/build-push-action@v5",
                "with": {
                    "context": ".",
                    "push": True,
                    "tags": "${{ steps.meta.outputs.tags }}",
                    "cache-from": "type=gha",
                    "cache-to": "type=gha,mode=max",
                },
            },
        ],
    }

    # Deploy to staging
    staging_job: dict[str, Any] = {
        "runs-on": "ubuntu-latest",
        "needs": "build",
        "environment": "staging",
        "steps": [
            {"uses": "actions/checkout@v4"},
            {
                "name": "Set up Python",
                "uses": "actions/setup-python@v5",
                "with": {"python-version": python_version},
            },
            {
                "name": "Install dependencies",
                "run": "pip install -e '.'",
            },
            {
                "name": "Deploy to staging",
                "run": (
                    "python -m src.cicd.deployer deploy"
                    " --model ${{ env.MODEL_NAME }}"
                    " --version ${{ github.event.inputs.model_version }}"
                    " --strategy ${{ github.event.inputs.strategy }}"
                    " --environment staging"
                ),
            },
            {
                "name": "Run smoke tests",
                "run": "python -m pytest tests/smoke/ -v",
            },
        ],
    }
    workflow["jobs"]["deploy-staging"] = staging_job

    # Deploy to production
    prod_job: dict[str, Any] = {
        "runs-on": "ubuntu-latest",
        "needs": "deploy-staging",
        "if": "${{ github.event.inputs.environment == 'production' }}",
        "environment": {
            "name": "production",
        },
        "steps": [
            {"uses": "actions/checkout@v4"},
            {
                "name": "Set up Python",
                "uses": "actions/setup-python@v5",
                "with": {"python-version": python_version},
            },
            {
                "name": "Install dependencies",
                "run": "pip install -e '.'",
            },
            {
                "name": "Deploy to production",
                "run": (
                    "python -m src.cicd.deployer deploy"
                    " --model ${{ env.MODEL_NAME }}"
                    " --version ${{ github.event.inputs.model_version }}"
                    " --strategy ${{ github.event.inputs.strategy }}"
                    " --environment production"
                ),
            },
            {
                "name": "Monitor deployment",
                "run": (
                    "python -m src.cicd.rollback monitor"
                    " --deployment-id ${{ steps.deploy.outputs.deployment_id }}"
                    " --duration 300"
                ),
            },
        ],
    }

    if requires_approval:
        prod_job["environment"]["url"] = f"https://{model_name}.example.com"

    workflow["jobs"]["deploy-production"] = prod_job

    if extra_steps:
        workflow["jobs"]["deploy-production"]["steps"].extend(extra_steps)

    return yaml.dump(workflow, default_flow_style=False, sort_keys=False)


def generate_workflow_files(
    model_name: str,
    output_dir: str = ".github/workflows",
    **kwargs: Any,
) -> dict[str, str]:
    """Generate both CI and CD workflow files."""
    ci_yaml = generate_ci_workflow(model_name, **{k: v for k, v in kwargs.items() if k in {"python_version", "test_command", "lint_command", "branches"}})
    cd_yaml = generate_cd_workflow(model_name, **{k: v for k, v in kwargs.items() if k in {"python_version", "deployment_strategy", "environments", "requires_approval", "registry_url"}})

    return {
        f"{output_dir}/model_ci.yml": ci_yaml,
        f"{output_dir}/model_cd.yml": cd_yaml,
    }
