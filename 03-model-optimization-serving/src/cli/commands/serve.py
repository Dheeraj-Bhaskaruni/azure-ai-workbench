"""CLI command for model serving."""

from __future__ import annotations

import typer

app = typer.Typer(no_args_is_help=True)


@app.command("run")
def serve(
    model: str = typer.Option(
        "meta-llama/Llama-2-7b-chat-hf", help="Model name or path"
    ),
    backend: str = typer.Option("pytorch", help="Backend: pytorch, onnx, vllm"),
    host: str = typer.Option("0.0.0.0", help="Server host"),
    port: int = typer.Option(8000, help="Server port"),
    workers: int = typer.Option(1, help="Number of workers"),
    max_batch_size: int = typer.Option(32, help="Maximum batch size"),
    batch_timeout_ms: float = typer.Option(50.0, help="Batch timeout in ms"),
    max_model_len: int = typer.Option(4096, help="Maximum model sequence length"),
    dtype: str = typer.Option("float16", help="Model dtype: float16, bfloat16, float32"),
    device_map: str = typer.Option("auto", help="Device map strategy"),
    trust_remote_code: bool = typer.Option(False, help="Trust remote code"),
    api_key: str = typer.Option(None, help="API key for authentication"),
    log_level: str = typer.Option("info", help="Log level"),
    cors_origins: str = typer.Option("*", help="CORS origins (comma-separated)"),
    ssl_certfile: str = typer.Option(None, help="SSL certificate file"),
    ssl_keyfile: str = typer.Option(None, help="SSL key file"),
) -> None:
    """Start the model serving API server."""
    import os

    os.environ["MODEL_MODEL_NAME_OR_PATH"] = model
    os.environ["MODEL_TORCH_DTYPE"] = dtype
    os.environ["MODEL_DEVICE_MAP"] = device_map
    os.environ["MODEL_MAX_MODEL_LEN"] = str(max_model_len)
    os.environ["MODEL_TRUST_REMOTE_CODE"] = str(trust_remote_code).lower()
    os.environ["SERVING_BACKEND"] = backend
    os.environ["SERVING_HOST"] = host
    os.environ["SERVING_PORT"] = str(port)
    os.environ["SERVING_WORKERS"] = str(workers)
    os.environ["SERVING_MAX_BATCH_SIZE"] = str(max_batch_size)
    os.environ["SERVING_BATCH_TIMEOUT_MS"] = str(batch_timeout_ms)
    os.environ["MONITORING_LOG_LEVEL"] = log_level.upper()

    if api_key:
        os.environ["SERVING_API_KEY"] = api_key

    typer.echo(f"Starting model serving server:")
    typer.echo(f"  Model:    {model}")
    typer.echo(f"  Backend:  {backend}")
    typer.echo(f"  Address:  {host}:{port}")
    typer.echo(f"  Workers:  {workers}")
    typer.echo(f"  Dtype:    {dtype}")

    import uvicorn

    uvicorn_kwargs: dict = {
        "app": "src.serving.server:app",
        "host": host,
        "port": port,
        "workers": workers,
        "log_level": log_level.lower(),
        "access_log": True,
    }

    if ssl_certfile and ssl_keyfile:
        uvicorn_kwargs["ssl_certfile"] = ssl_certfile
        uvicorn_kwargs["ssl_keyfile"] = ssl_keyfile

    uvicorn.run(**uvicorn_kwargs)
