"""CLI command for model quantization."""

from __future__ import annotations

from pathlib import Path

import typer

app = typer.Typer(no_args_is_help=True)


@app.command("run")
def quantize(
    model: str = typer.Option(..., help="Model name or path"),
    method: str = typer.Option("gptq", help="Quantization method: gptq, awq, gguf, dynamic"),
    bits: int = typer.Option(4, help="Quantization bits: 4 or 8"),
    output_dir: str = typer.Option("./quantized_models", help="Output directory"),
    group_size: int = typer.Option(128, help="Group size for GPTQ/AWQ"),
    calibration_dataset: str = typer.Option("wikitext", help="Calibration dataset"),
    calibration_samples: int = typer.Option(128, help="Number of calibration samples"),
    calibration_seq_len: int = typer.Option(2048, help="Calibration sequence length"),
    desc_act: bool = typer.Option(True, help="GPTQ: descending activation order"),
    sym: bool = typer.Option(True, help="GPTQ: symmetric quantization"),
    gguf_type: str = typer.Option("Q4_K_M", help="GGUF quantization type"),
    llama_cpp_path: str = typer.Option("llama.cpp", help="Path to llama.cpp directory"),
    benchmark_after: bool = typer.Option(False, help="Run benchmark after quantization"),
) -> None:
    """Quantize a model using the specified method."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    typer.echo(f"Quantizing {model} with {method} ({bits}-bit)")

    if method == "gptq":
        from src.quantization.gptq_quantizer import GPTQQuantizer

        quantizer = GPTQQuantizer(
            model_name_or_path=model,
            output_dir=output_path,
            bits=bits,
            group_size=group_size,
            desc_act=desc_act,
            sym=sym,
        )
        result = quantizer.quantize(
            calibration_dataset=calibration_dataset,
            calibration_samples=calibration_samples,
            calibration_seq_len=calibration_seq_len,
        )

    elif method == "awq":
        from src.quantization.awq_quantizer import AWQQuantizer

        quantizer = AWQQuantizer(
            model_name_or_path=model,
            output_dir=output_path,
            bits=bits,
            group_size=group_size,
        )
        result = quantizer.quantize(
            calibration_dataset=calibration_dataset,
            calibration_samples=calibration_samples,
            calibration_seq_len=calibration_seq_len,
        )

    elif method == "gguf":
        from src.quantization.gguf_converter import GGUFConverter

        quantizer = GGUFConverter(
            model_name_or_path=model,
            output_dir=output_path,
            quant_type=gguf_type,
            llama_cpp_path=Path(llama_cpp_path),
        )
        result = quantizer.quantize()

    elif method == "dynamic":
        from src.quantization.dynamic_quantizer import DynamicQuantizer

        quantizer = DynamicQuantizer(
            model_name_or_path=model,
            output_dir=output_path,
            bits=bits,
        )
        result = quantizer.quantize()

    else:
        typer.echo(f"Unknown quantization method: {method}")
        raise typer.Exit(1)

    typer.echo(f"\nQuantization complete!")
    typer.echo(f"  Method:           {result.method}")
    typer.echo(f"  Bits:             {result.bits}")
    typer.echo(f"  Original size:    {result.original_size_mb:.1f} MB")
    typer.echo(f"  Quantized size:   {result.quantized_size_mb:.1f} MB")
    typer.echo(f"  Compression:      {result.compression_ratio:.1f}x")
    typer.echo(f"  Size reduction:   {result.size_reduction_pct:.1f}%")
    typer.echo(f"  Duration:         {result.duration_seconds:.1f}s")
    typer.echo(f"  Output:           {result.output_path}")

    if benchmark_after:
        typer.echo("\nRunning benchmark on quantized model...")
        from transformers import AutoTokenizer

        from src.quantization.benchmark import benchmark_model

        tokenizer = AutoTokenizer.from_pretrained(str(result.output_path))
        loaded_model = quantizer.load_quantized(result.output_path)
        bench = benchmark_model(
            model=loaded_model,
            tokenizer=tokenizer,
            num_samples=20,
        )
        typer.echo(f"  {bench.summary()}")
