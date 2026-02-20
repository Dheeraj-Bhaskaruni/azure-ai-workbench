"""
Tests for monitoring components: collector, drift, quality, alerts.
"""
from __future__ import annotations

import pytest
import numpy as np

from src.monitoring.collector import MetricsCollector
from src.monitoring.drift_detector import DriftDetector, DriftType, KSTestDetector, PSIDetector
from src.monitoring.quality_monitor import QualityMonitor
from src.monitoring.alerter import AlertManager, AlertSeverity, AlertStatus
from src.monitoring.bias_monitor import BiasMonitor


class TestMetricsCollector:
    def test_record_prediction(self, metrics_collector: MetricsCollector) -> None:
        record = metrics_collector.record_prediction(
            model_name="model-a",
            model_version="1.0.0",
            input_data={"feature1": 0.5},
            output=0.8,
            latency_ms=15.0,
        )
        assert record.model_name == "model-a"
        assert record.latency_ms == 15.0

    def test_aggregate(self, metrics_collector: MetricsCollector) -> None:
        for i in range(100):
            metrics_collector.record_prediction(
                model_name="model-a",
                model_version="1.0.0",
                input_data={"x": i},
                output=float(i),
                latency_ms=10.0 + i * 0.1,
                error="error" if i % 20 == 0 else None,
            )

        agg = metrics_collector.aggregate("model-a", window_seconds=3600)
        assert agg.request_count == 100
        assert agg.error_count == 5
        assert agg.error_rate == pytest.approx(0.05)
        assert agg.latency_p50_ms > 0

    def test_throughput(self, metrics_collector: MetricsCollector) -> None:
        for _ in range(50):
            metrics_collector.record_prediction("model-a", "1.0.0", {}, 0, 5.0)
        rps = metrics_collector.get_throughput("model-a", window_seconds=60)
        assert rps > 0

    def test_error_breakdown(self, metrics_collector: MetricsCollector) -> None:
        metrics_collector.record_prediction("m", "1.0", {}, 0, 5.0, error="timeout")
        metrics_collector.record_prediction("m", "1.0", {}, 0, 5.0, error="timeout")
        metrics_collector.record_prediction("m", "1.0", {}, 0, 5.0, error="oom")

        breakdown = metrics_collector.get_error_breakdown("m")
        assert breakdown["timeout"] == 2
        assert breakdown["oom"] == 1


class TestDriftDetector:
    def test_ks_no_drift(self) -> None:
        np.random.seed(42)
        ref = np.random.normal(0, 1, 1000)
        cur = np.random.normal(0, 1, 1000)

        detector = KSTestDetector(threshold=0.05)
        result = detector.test(ref, cur, feature_name="feature1")
        assert result.drift_type == DriftType.NO_DRIFT

    def test_ks_with_drift(self) -> None:
        np.random.seed(42)
        ref = np.random.normal(0, 1, 1000)
        cur = np.random.normal(2, 1, 1000)  # Shifted mean

        detector = KSTestDetector(threshold=0.05)
        result = detector.test(ref, cur, feature_name="feature1")
        assert result.drift_type == DriftType.DRIFT

    def test_psi_no_drift(self) -> None:
        np.random.seed(42)
        ref = np.random.normal(0, 1, 1000)
        cur = np.random.normal(0, 1, 1000)

        detector = PSIDetector(threshold=0.2)
        result = detector.test(ref, cur, feature_name="feature1")
        assert result.statistic < 0.2

    def test_psi_with_drift(self) -> None:
        np.random.seed(42)
        ref = np.random.normal(0, 1, 1000)
        cur = np.random.normal(3, 2, 1000)

        detector = PSIDetector(threshold=0.2)
        result = detector.test(ref, cur, feature_name="feature1")
        assert result.drift_type == DriftType.DRIFT

    def test_unified_drift_detector(self) -> None:
        np.random.seed(42)
        ref_data = {"f1": np.random.normal(0, 1, 500), "f2": np.random.normal(5, 2, 500)}
        cur_data = {"f1": np.random.normal(0, 1, 500), "f2": np.random.normal(10, 2, 500)}

        detector = DriftDetector()
        report = detector.detect_feature_drift(ref_data, cur_data, model_name="test")
        assert report.has_drift
        assert "f2" in report.drifted_features


class TestQualityMonitor:
    def test_sample_recording(self) -> None:
        monitor = QualityMonitor(sample_rate=1.0)  # 100% sample rate for testing
        sample = monitor.record_prediction("model", "1.0", {"x": 1}, output=0.5)
        assert sample is not None

    def test_quality_scoring(self) -> None:
        monitor = QualityMonitor(sample_rate=1.0, quality_threshold=0.8)
        monitor.register_scorer("confidence", lambda output, _: output if isinstance(output, (int, float)) else 0.5)

        sample = monitor.record_prediction("model", "1.0", {"x": 1}, output=0.9)
        assert sample is not None
        assert sample.quality_score is not None
        assert sample.quality_score >= 0.8

        # Low quality
        sample_low = monitor.record_prediction("model", "1.0", {"x": 1}, output=0.3)
        assert sample_low is not None
        assert sample_low.flagged is True

    def test_generate_report(self) -> None:
        monitor = QualityMonitor(sample_rate=1.0)
        for i in range(10):
            monitor.record_prediction("model", "1.0", {}, output=float(i) / 10, force_sample=True)

        report = monitor.generate_report("model")
        assert report.total_samples == 10


class TestAlertManager:
    def test_fire_alert(self, alert_manager: AlertManager) -> None:
        alert = alert_manager.fire("High error rate", "Error rate > 5%", AlertSeverity.WARNING, "monitoring", model_name="model-a")
        assert alert.status == AlertStatus.ACTIVE
        assert alert.severity == AlertSeverity.WARNING

    def test_deduplication(self, alert_manager: AlertManager) -> None:
        a1 = alert_manager.fire("Same alert", "desc", AlertSeverity.WARNING, "monitoring", model_name="model")
        a2 = alert_manager.fire("Same alert", "desc", AlertSeverity.WARNING, "monitoring", model_name="model")
        assert a1.id == a2.id
        assert a2.count == 2

    def test_acknowledge_and_resolve(self, alert_manager: AlertManager) -> None:
        alert = alert_manager.fire("Test", "desc", AlertSeverity.INFO, "test")
        alert_manager.acknowledge(alert.id, by="alice")
        assert alert.status == AlertStatus.ACKNOWLEDGED

        alert_manager.resolve(alert.id)
        assert alert.status == AlertStatus.RESOLVED

    def test_summary(self, alert_manager: AlertManager) -> None:
        alert_manager.fire("Alert 1", "d", AlertSeverity.CRITICAL, "s")
        alert_manager.fire("Alert 2", "d", AlertSeverity.WARNING, "s")

        summary = alert_manager.get_summary()
        assert summary["total"] == 2
        assert summary["active"] == 2
        assert summary["critical"] == 1


class TestBiasMonitor:
    def test_demographic_parity(self) -> None:
        np.random.seed(42)
        monitor = BiasMonitor(demographic_parity_threshold=0.1)

        # Balanced predictions
        predictions = np.array([0.6, 0.7, 0.4, 0.8, 0.6, 0.7, 0.4, 0.8])
        protected = np.array([0, 0, 0, 0, 1, 1, 1, 1])

        result = monitor.compute_demographic_parity(predictions, protected)
        assert result.passed  # Same distribution

    def test_full_audit(self) -> None:
        np.random.seed(42)
        monitor = BiasMonitor()

        predictions = np.random.random(100)
        labels = (np.random.random(100) > 0.5).astype(float)
        protected = np.random.choice([0, 1], 100)

        report = monitor.full_audit("model", "1.0.0", predictions, labels, protected, "gender")
        assert len(report.metrics) == 5
        assert isinstance(report.overall_fair, bool)
