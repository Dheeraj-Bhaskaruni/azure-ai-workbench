"""Load test report generator from Locust CSV outputs."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional


@dataclass
class EndpointStats:
    """Statistics for a single endpoint from load testing."""

    name: str
    num_requests: int = 0
    num_failures: int = 0
    median_response_time_ms: float = 0.0
    avg_response_time_ms: float = 0.0
    min_response_time_ms: float = 0.0
    max_response_time_ms: float = 0.0
    p50_ms: float = 0.0
    p75_ms: float = 0.0
    p90_ms: float = 0.0
    p95_ms: float = 0.0
    p99_ms: float = 0.0
    requests_per_second: float = 0.0
    failures_per_second: float = 0.0

    @property
    def error_rate(self) -> float:
        if self.num_requests == 0:
            return 0.0
        return self.num_failures / self.num_requests

    @property
    def success_rate(self) -> float:
        return 1.0 - self.error_rate


@dataclass
class LoadTestReport:
    """Complete load test report."""

    scenario_name: str
    total_requests: int = 0
    total_failures: int = 0
    avg_rps: float = 0.0
    peak_rps: float = 0.0
    avg_response_time_ms: float = 0.0
    p50_ms: float = 0.0
    p95_ms: float = 0.0
    p99_ms: float = 0.0
    endpoints: list[EndpointStats] = field(default_factory=list)
    errors: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def error_rate(self) -> float:
        if self.total_requests == 0:
            return 0.0
        return self.total_failures / self.total_requests

    def summary(self) -> str:
        """Human-readable summary."""
        lines = [
            f"Load Test Report: {self.scenario_name}",
            f"{'=' * 60}",
            f"Total Requests:    {self.total_requests:,}",
            f"Total Failures:    {self.total_failures:,}",
            f"Error Rate:        {self.error_rate:.2%}",
            f"Avg RPS:           {self.avg_rps:.1f}",
            f"Peak RPS:          {self.peak_rps:.1f}",
            f"Avg Response Time: {self.avg_response_time_ms:.1f}ms",
            f"P50 Latency:       {self.p50_ms:.1f}ms",
            f"P95 Latency:       {self.p95_ms:.1f}ms",
            f"P99 Latency:       {self.p99_ms:.1f}ms",
            "",
            "Endpoint Breakdown:",
            f"{'-' * 60}",
        ]

        for ep in self.endpoints:
            lines.append(
                f"  {ep.name}: {ep.num_requests} reqs, "
                f"{ep.avg_response_time_ms:.0f}ms avg, "
                f"{ep.error_rate:.2%} errors"
            )

        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        """Convert to serializable dict."""
        return {
            "scenario_name": self.scenario_name,
            "total_requests": self.total_requests,
            "total_failures": self.total_failures,
            "error_rate": self.error_rate,
            "avg_rps": self.avg_rps,
            "peak_rps": self.peak_rps,
            "avg_response_time_ms": self.avg_response_time_ms,
            "p50_ms": self.p50_ms,
            "p95_ms": self.p95_ms,
            "p99_ms": self.p99_ms,
            "endpoints": [
                {
                    "name": ep.name,
                    "num_requests": ep.num_requests,
                    "num_failures": ep.num_failures,
                    "error_rate": ep.error_rate,
                    "avg_response_time_ms": ep.avg_response_time_ms,
                    "p95_ms": ep.p95_ms,
                    "p99_ms": ep.p99_ms,
                    "requests_per_second": ep.requests_per_second,
                }
                for ep in self.endpoints
            ],
        }


class ReportGenerator:
    """Generate load test reports from Locust CSV output files."""

    def __init__(self, csv_prefix: str) -> None:
        self.csv_prefix = csv_prefix
        self._stats_file = Path(f"{csv_prefix}_stats.csv")
        self._stats_history_file = Path(f"{csv_prefix}_stats_history.csv")
        self._failures_file = Path(f"{csv_prefix}_failures.csv")

    def generate(self, scenario_name: str = "load_test") -> LoadTestReport:
        """Generate a report from Locust CSV files.

        Args:
            scenario_name: Name for this test scenario.

        Returns:
            LoadTestReport with parsed results.
        """
        report = LoadTestReport(scenario_name=scenario_name)

        if self._stats_file.exists():
            self._parse_stats(report)

        if self._stats_history_file.exists():
            self._parse_history(report)

        if self._failures_file.exists():
            self._parse_failures(report)

        return report

    def _parse_stats(self, report: LoadTestReport) -> None:
        """Parse the stats CSV file."""
        with open(self._stats_file, newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                name = row.get("Name", "")

                if name == "Aggregated":
                    report.total_requests = _safe_int(row.get("Request Count", "0"))
                    report.total_failures = _safe_int(row.get("Failure Count", "0"))
                    report.avg_response_time_ms = _safe_float(row.get("Average Response Time", "0"))
                    report.avg_rps = _safe_float(row.get("Requests/s", "0"))
                    report.p50_ms = _safe_float(row.get("50%", "0"))
                    report.p95_ms = _safe_float(row.get("95%", "0"))
                    report.p99_ms = _safe_float(row.get("99%", "0"))
                    continue

                ep = EndpointStats(
                    name=name,
                    num_requests=_safe_int(row.get("Request Count", "0")),
                    num_failures=_safe_int(row.get("Failure Count", "0")),
                    avg_response_time_ms=_safe_float(row.get("Average Response Time", "0")),
                    min_response_time_ms=_safe_float(row.get("Min Response Time", "0")),
                    max_response_time_ms=_safe_float(row.get("Max Response Time", "0")),
                    median_response_time_ms=_safe_float(row.get("Median Response Time", "0")),
                    requests_per_second=_safe_float(row.get("Requests/s", "0")),
                    failures_per_second=_safe_float(row.get("Failures/s", "0")),
                    p50_ms=_safe_float(row.get("50%", "0")),
                    p75_ms=_safe_float(row.get("75%", "0")),
                    p90_ms=_safe_float(row.get("90%", "0")),
                    p95_ms=_safe_float(row.get("95%", "0")),
                    p99_ms=_safe_float(row.get("99%", "0")),
                )
                report.endpoints.append(ep)

    def _parse_history(self, report: LoadTestReport) -> None:
        """Parse the stats history CSV for peak RPS."""
        peak_rps = 0.0
        with open(self._stats_history_file, newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                rps = _safe_float(row.get("Requests/s", "0"))
                if rps > peak_rps:
                    peak_rps = rps
        report.peak_rps = peak_rps

    def _parse_failures(self, report: LoadTestReport) -> None:
        """Parse the failures CSV file."""
        with open(self._failures_file, newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                report.errors.append(dict(row))

    def save_json(self, report: LoadTestReport, output_path: str) -> None:
        """Save report as JSON.

        Args:
            report: Report to save.
            output_path: Output file path.
        """
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(report.to_dict(), f, indent=2)

    def save_text(self, report: LoadTestReport, output_path: str) -> None:
        """Save report as text.

        Args:
            report: Report to save.
            output_path: Output file path.
        """
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            f.write(report.summary())


def _safe_int(value: str) -> int:
    """Safely parse an integer from a string."""
    try:
        return int(float(value))
    except (ValueError, TypeError):
        return 0


def _safe_float(value: str) -> float:
    """Safely parse a float from a string."""
    try:
        return float(value)
    except (ValueError, TypeError):
        return 0.0
