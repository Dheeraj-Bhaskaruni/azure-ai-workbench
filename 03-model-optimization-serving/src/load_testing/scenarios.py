"""Pre-defined load testing scenarios: sustained, burst, and ramp-up."""

from __future__ import annotations

import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

LOCUSTFILE_PATH = Path(__file__).parent / "locustfile.py"


@dataclass
class ScenarioConfig:
    """Configuration for a load test scenario."""

    name: str
    description: str
    host: str = "http://localhost:8000"
    users: int = 10
    spawn_rate: float = 1.0
    run_time: str = "60s"
    locustfile: str = str(LOCUSTFILE_PATH)
    user_classes: Optional[list[str]] = None
    headless: bool = True
    csv_prefix: Optional[str] = None
    html_report: Optional[str] = None

    def to_locust_args(self) -> list[str]:
        """Convert config to locust CLI arguments."""
        args = [
            sys.executable, "-m", "locust",
            "-f", self.locustfile,
            "--host", self.host,
            "-u", str(self.users),
            "-r", str(self.spawn_rate),
            "-t", self.run_time,
        ]

        if self.headless:
            args.append("--headless")

        if self.csv_prefix:
            args.extend(["--csv", self.csv_prefix])

        if self.html_report:
            args.extend(["--html", self.html_report])

        if self.user_classes:
            args.extend(self.user_classes)

        return args


def sustained_load(
    host: str = "http://localhost:8000",
    users: int = 20,
    duration: str = "300s",
    output_dir: str = "./load_test_results",
) -> ScenarioConfig:
    """Create a sustained load scenario.

    Maintains a constant number of concurrent users for a fixed duration.

    Args:
        host: Target server host.
        users: Number of concurrent users.
        duration: Test duration (e.g., '300s', '5m').
        output_dir: Directory for result files.

    Returns:
        ScenarioConfig for the sustained load test.
    """
    return ScenarioConfig(
        name="sustained_load",
        description=f"Sustained load: {users} users for {duration}",
        host=host,
        users=users,
        spawn_rate=users,  # All users spawn immediately
        run_time=duration,
        csv_prefix=f"{output_dir}/sustained",
        html_report=f"{output_dir}/sustained_report.html",
        user_classes=["ChatCompletionUser"],
    )


def burst_load(
    host: str = "http://localhost:8000",
    users: int = 100,
    duration: str = "60s",
    output_dir: str = "./load_test_results",
) -> ScenarioConfig:
    """Create a burst load scenario.

    Rapidly spawns many users to simulate traffic spikes.

    Args:
        host: Target server host.
        users: Peak number of concurrent users.
        duration: Test duration.
        output_dir: Directory for result files.

    Returns:
        ScenarioConfig for the burst load test.
    """
    return ScenarioConfig(
        name="burst_load",
        description=f"Burst load: {users} users, rapid spawn for {duration}",
        host=host,
        users=users,
        spawn_rate=users,  # All at once
        run_time=duration,
        csv_prefix=f"{output_dir}/burst",
        html_report=f"{output_dir}/burst_report.html",
        user_classes=["HighThroughputUser"],
    )


def ramp_up(
    host: str = "http://localhost:8000",
    max_users: int = 50,
    spawn_rate: float = 2.0,
    duration: str = "180s",
    output_dir: str = "./load_test_results",
) -> ScenarioConfig:
    """Create a ramp-up load scenario.

    Gradually increases users to find the breaking point.

    Args:
        host: Target server host.
        max_users: Maximum number of concurrent users.
        spawn_rate: Users spawned per second.
        duration: Total test duration.
        output_dir: Directory for result files.

    Returns:
        ScenarioConfig for the ramp-up test.
    """
    return ScenarioConfig(
        name="ramp_up",
        description=f"Ramp-up: 0 -> {max_users} users at {spawn_rate}/s for {duration}",
        host=host,
        users=max_users,
        spawn_rate=spawn_rate,
        run_time=duration,
        csv_prefix=f"{output_dir}/ramp_up",
        html_report=f"{output_dir}/ramp_up_report.html",
        user_classes=["ChatCompletionUser"],
    )


def run_scenario(config: ScenarioConfig) -> subprocess.CompletedProcess:
    """Execute a load test scenario.

    Args:
        config: Scenario configuration.

    Returns:
        CompletedProcess with the result.
    """
    args = config.to_locust_args()

    if config.csv_prefix:
        output_dir = Path(config.csv_prefix).parent
        output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Running scenario: {config.name}")
    print(f"  Description: {config.description}")
    print(f"  Command: {' '.join(args)}")

    result = subprocess.run(
        args,
        capture_output=True,
        text=True,
        timeout=600,
    )

    if result.returncode != 0:
        print(f"Scenario failed:\n{result.stderr}")
    else:
        print(f"Scenario completed successfully")

    return result


def run_all_scenarios(
    host: str = "http://localhost:8000",
    output_dir: str = "./load_test_results",
) -> dict[str, subprocess.CompletedProcess]:
    """Run all predefined scenarios sequentially.

    Args:
        host: Target server host.
        output_dir: Directory for result files.

    Returns:
        Dict mapping scenario names to their CompletedProcess results.
    """
    scenarios = [
        sustained_load(host=host, output_dir=output_dir),
        ramp_up(host=host, output_dir=output_dir),
        burst_load(host=host, output_dir=output_dir),
    ]

    results: dict[str, subprocess.CompletedProcess] = {}
    for scenario in scenarios:
        results[scenario.name] = run_scenario(scenario)

    return results
