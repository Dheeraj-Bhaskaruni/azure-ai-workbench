"""Typer CLI application for the Model Optimization & Serving Pipeline."""

from __future__ import annotations

import typer

from src.cli.commands.azure_deploy import app as azure_app
from src.cli.commands.benchmark import app as benchmark_app
from src.cli.commands.export import app as export_app
from src.cli.commands.quantize import app as quantize_app
from src.cli.commands.serve import app as serve_app

app = typer.Typer(
    name="model-serving",
    help="Model Optimization & Serving Pipeline CLI",
    add_completion=True,
    no_args_is_help=True,
)

app.add_typer(quantize_app, name="quantize", help="Quantize models")
app.add_typer(export_app, name="export-onnx", help="Export models to ONNX")
app.add_typer(serve_app, name="serve", help="Serve models via API")
app.add_typer(benchmark_app, name="benchmark", help="Benchmark models")
app.add_typer(azure_app, name="azure", help="Azure deployment & model registry")


@app.command()
def load_test(
    host: str = typer.Option("http://localhost:8000", help="Target host URL"),
    scenario: str = typer.Option("sustained", help="Scenario: sustained, burst, ramp_up"),
    users: int = typer.Option(20, help="Number of concurrent users"),
    duration: str = typer.Option("60s", help="Test duration"),
    output_dir: str = typer.Option("./load_test_results", help="Output directory"),
) -> None:
    """Run load tests against the serving endpoint."""
    from src.load_testing.scenarios import burst_load, ramp_up, run_scenario, sustained_load

    scenario_map = {
        "sustained": lambda: sustained_load(host=host, users=users, duration=duration, output_dir=output_dir),
        "burst": lambda: burst_load(host=host, users=users, duration=duration, output_dir=output_dir),
        "ramp_up": lambda: ramp_up(host=host, max_users=users, duration=duration, output_dir=output_dir),
    }

    factory = scenario_map.get(scenario)
    if factory is None:
        typer.echo(f"Unknown scenario: {scenario}. Choose from: {list(scenario_map.keys())}")
        raise typer.Exit(1)

    config = factory()
    typer.echo(f"Running {scenario} load test: {config.description}")
    result = run_scenario(config)

    if result.returncode == 0:
        typer.echo("Load test completed successfully.")

        from src.load_testing.report import ReportGenerator
        if config.csv_prefix:
            gen = ReportGenerator(config.csv_prefix)
            report = gen.generate(scenario_name=scenario)
            typer.echo(report.summary())
            gen.save_json(report, f"{output_dir}/{scenario}_report.json")
    else:
        typer.echo(f"Load test failed with exit code {result.returncode}")
        raise typer.Exit(1)


@app.command()
def version() -> None:
    """Show version information."""
    typer.echo("Model Optimization & Serving Pipeline v1.0.0")


def main() -> None:
    """CLI entry point."""
    app()


if __name__ == "__main__":
    main()
