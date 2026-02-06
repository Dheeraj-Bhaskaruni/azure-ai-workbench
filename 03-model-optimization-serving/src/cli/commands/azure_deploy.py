"""CLI commands for Azure deployment operations."""

from __future__ import annotations

from pathlib import Path

import typer

app = typer.Typer(help="Azure deployment operations")


@app.command("upload-model")
def upload_model(
    local_dir: str = typer.Argument(..., help="Local model directory"),
    model_name: str = typer.Option(..., help="Model name"),
    version: str = typer.Option("1", help="Model version"),
    storage_url: str = typer.Option(..., envvar="AZURE_STORAGE_URL", help="Storage account URL"),
    container: str = typer.Option("model-artifacts", help="Blob container name"),
) -> None:
    """Upload optimized model artifacts to Azure Blob Storage."""
    from src.azure_integration.blob_storage import AzureBlobModelStore

    store = AzureBlobModelStore(storage_account_url=storage_url, container_name=container)
    prefix = store.upload_model(local_dir, model_name, version)
    typer.echo(f"Uploaded to: {container}/{prefix}")


@app.command("download-model")
def download_model(
    model_name: str = typer.Option(..., help="Model name"),
    version: str = typer.Option("1", help="Model version"),
    output_dir: str = typer.Option("./downloaded_model", help="Output directory"),
    storage_url: str = typer.Option(..., envvar="AZURE_STORAGE_URL", help="Storage account URL"),
    container: str = typer.Option("model-artifacts", help="Blob container name"),
) -> None:
    """Download model artifacts from Azure Blob Storage."""
    from src.azure_integration.blob_storage import AzureBlobModelStore

    store = AzureBlobModelStore(storage_account_url=storage_url, container_name=container)
    store.download_model(model_name, version, output_dir)
    typer.echo(f"Downloaded to: {output_dir}")


@app.command("deploy-aci")
def deploy_aci(
    name: str = typer.Option(..., help="Container group name"),
    image: str = typer.Option(..., help="Docker image to deploy"),
    port: int = typer.Option(8000, help="Port to expose"),
    cpu: float = typer.Option(2.0, help="CPU cores"),
    memory: float = typer.Option(4.0, help="Memory in GB"),
    subscription_id: str = typer.Option(..., envvar="AZURE_SUBSCRIPTION_ID"),
    resource_group: str = typer.Option(..., envvar="AZURE_RESOURCE_GROUP"),
) -> None:
    """Deploy the serving container to Azure Container Instances."""
    from src.azure_integration.container_deployer import AzureContainerDeployer

    deployer = AzureContainerDeployer(
        subscription_id=subscription_id,
        resource_group=resource_group,
    )
    result = deployer.deploy(
        name=name,
        image=image,
        port=port,
        cpu=cpu,
        memory_gb=memory,
    )
    typer.echo(f"Deployed: {result['name']}")
    typer.echo(f"  IP: {result['ip_address']}:{result['port']}")
    typer.echo(f"  State: {result['state']}")


@app.command("status")
def deployment_status(
    name: str = typer.Argument(..., help="Container group name"),
    subscription_id: str = typer.Option(..., envvar="AZURE_SUBSCRIPTION_ID"),
    resource_group: str = typer.Option(..., envvar="AZURE_RESOURCE_GROUP"),
) -> None:
    """Check the status of an ACI deployment."""
    from src.azure_integration.container_deployer import AzureContainerDeployer

    deployer = AzureContainerDeployer(
        subscription_id=subscription_id,
        resource_group=resource_group,
    )
    status = deployer.get_status(name)
    typer.echo(f"Name: {status['name']}")
    typer.echo(f"State: {status['provisioning_state']}")
    typer.echo(f"IP: {status['ip_address']}")
    for c in status["containers"]:
        typer.echo(f"  Container '{c['name']}': {c['state']}")


@app.command("register-model")
def register_model_azure_ml(
    name: str = typer.Option(..., help="Model name"),
    version: str = typer.Option("1", help="Version"),
    local_path: str = typer.Option(..., help="Path to model artifacts"),
    optimization: str = typer.Option("none", help="Optimization method"),
    base_model: str = typer.Option("", help="Base HuggingFace model"),
    subscription_id: str = typer.Option(..., envvar="AZURE_ML_SUBSCRIPTION_ID"),
    resource_group: str = typer.Option(..., envvar="AZURE_ML_RESOURCE_GROUP"),
    workspace: str = typer.Option(..., envvar="AZURE_ML_WORKSPACE_NAME"),
) -> None:
    """Register an optimized model in Azure ML Model Registry."""
    from src.azure_integration.ml_registry import AzureMLModelSync

    sync = AzureMLModelSync(
        subscription_id=subscription_id,
        resource_group=resource_group,
        workspace_name=workspace,
    )
    result = sync.register_optimized_model(
        name=name,
        version=version,
        local_path=local_path,
        optimization_method=optimization,
        base_model=base_model,
    )
    typer.echo(f"Registered: {result['name']} v{result['version']}")


@app.command("list-models")
def list_azure_ml_models(
    name: str = typer.Option(None, help="Filter by model name"),
    subscription_id: str = typer.Option(..., envvar="AZURE_ML_SUBSCRIPTION_ID"),
    resource_group: str = typer.Option(..., envvar="AZURE_ML_RESOURCE_GROUP"),
    workspace: str = typer.Option(..., envvar="AZURE_ML_WORKSPACE_NAME"),
) -> None:
    """List models in Azure ML Model Registry."""
    from src.azure_integration.ml_registry import AzureMLModelSync

    sync = AzureMLModelSync(
        subscription_id=subscription_id,
        resource_group=resource_group,
        workspace_name=workspace,
    )
    models = sync.list_models(name=name)
    if not models:
        typer.echo("No models found.")
        return
    for m in models:
        opt = m.get("tags", {}).get("optimization_method", "N/A")
        typer.echo(f"  {m['name']} v{m['version']} [{opt}]")
