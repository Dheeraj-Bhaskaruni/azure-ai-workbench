"""CLI command for ONNX export."""

from __future__ import annotations

from pathlib import Path

import typer

app = typer.Typer(no_args_is_help=True)


@app.command("run")
def export_onnx(
    model: str = typer.Option(..., help="Model name or path"),
    output_dir: str = typer.Option("./onnx_models", help="Output directory"),
    opset_version: int = typer.Option(17, help="ONNX opset version"),
    fp16: bool = typer.Option(True, help="Convert to FP16"),
    optimize: bool = typer.Option(True, help="Apply graph optimizations"),
    validate: bool = typer.Option(True, help="Validate ONNX vs PyTorch output"),
    benchmark_after: bool = typer.Option(False, help="Run benchmark after export"),
    max_length: int = typer.Option(512, help="Sample sequence length for tracing"),
    num_heads: int = typer.Option(32, help="Number of attention heads (for optimizer)"),
    hidden_size: int = typer.Option(4096, help="Hidden size (for optimizer)"),
) -> None:
    """Export a HuggingFace model to ONNX format."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    typer.echo(f"Exporting {model} to ONNX (opset={opset_version}, fp16={fp16})")

    from src.onnx_export.exporter import ONNXExporter

    exporter = ONNXExporter(
        model_name_or_path=model,
        output_dir=output_path,
        opset_version=opset_version,
        fp16=fp16,
    )

    onnx_path = exporter.export(max_length=max_length)
    typer.echo(f"ONNX model exported to: {onnx_path}")

    file_size = onnx_path.stat().st_size / (1024 * 1024)
    typer.echo(f"  Size: {file_size:.1f} MB")

    if optimize:
        typer.echo("\nApplying ONNX optimizations...")
        from src.onnx_export.optimizer import ONNXOptimizer

        optimizer = ONNXOptimizer(
            model_type="gpt2",
            num_heads=num_heads,
            hidden_size=hidden_size,
        )
        optimized_path = optimizer.optimize(
            input_path=onnx_path,
            fp16=fp16,
        )
        opt_size = optimized_path.stat().st_size / (1024 * 1024)
        typer.echo(f"  Optimized model: {optimized_path} ({opt_size:.1f} MB)")
        onnx_path = optimized_path

    if validate:
        typer.echo("\nValidating ONNX model against PyTorch...")
        from src.onnx_export.validator import ONNXValidator

        validator = ONNXValidator(
            pytorch_model_path=model,
            onnx_model_path=onnx_path,
        )
        result = validator.validate()

        status = "PASSED" if result.is_valid else "FAILED"
        typer.echo(f"  Validation: {status}")
        typer.echo(f"  Max absolute error: {result.max_absolute_error:.6f}")
        typer.echo(f"  Cosine similarity:  {result.cosine_similarity:.6f}")
        typer.echo(f"  Mismatch rate:      {result.mismatch_rate:.4%}")

    if benchmark_after:
        typer.echo("\nRunning ONNX vs PyTorch benchmark...")
        from src.onnx_export.benchmark import ONNXBenchmarker

        benchmarker = ONNXBenchmarker(
            pytorch_model_path=model,
            onnx_model_path=onnx_path,
        )
        results = benchmarker.benchmark(
            num_samples=50,
            sequence_lengths=[32, 128],
            batch_sizes=[1],
        )
        for r in results:
            typer.echo(f"  seq={r.sequence_length}, bs={r.batch_size}: {r.summary()}")
