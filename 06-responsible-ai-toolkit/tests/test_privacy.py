"""Tests for the privacy module."""

from __future__ import annotations

import numpy as np
import pytest

from src.privacy.differential_privacy import (
    DifferentialPrivacy,
    NoiseMechanism,
    PrivacyBudgetTracker,
)
from src.privacy.pii_scanner import PIIScanner, PIIType


class TestPIIScanner:
    """Tests for the PIIScanner."""

    def test_detect_email(self):
        scanner = PIIScanner()
        result = scanner.scan("Contact me at john@example.com")
        assert result.has_pii
        assert PIIType.EMAIL in result.pii_types_found
        assert any(m.text == "john@example.com" for m in result.matches)

    def test_detect_phone(self):
        scanner = PIIScanner()
        result = scanner.scan("Call me at (555) 123-4567")
        assert result.has_pii
        assert PIIType.PHONE in result.pii_types_found

    def test_detect_ssn(self):
        scanner = PIIScanner()
        result = scanner.scan("SSN: 123-45-6789")
        assert result.has_pii
        assert PIIType.SSN in result.pii_types_found

    def test_detect_credit_card(self):
        scanner = PIIScanner()
        result = scanner.scan("Card: 4111-1111-1111-1111")
        assert result.has_pii
        assert PIIType.CREDIT_CARD in result.pii_types_found

    def test_detect_ip_address(self):
        scanner = PIIScanner()
        result = scanner.scan("Server at 192.168.1.100")
        assert result.has_pii
        assert PIIType.IP_ADDRESS in result.pii_types_found

    def test_no_pii_in_clean_text(self):
        scanner = PIIScanner()
        result = scanner.scan("The weather is nice today.")
        assert not result.has_pii

    def test_redact_email(self):
        scanner = PIIScanner()
        redacted = scanner.redact("Contact john@example.com for info")
        assert "john@example.com" not in redacted
        assert "EMAIL" in redacted

    def test_redact_specific_types(self):
        scanner = PIIScanner()
        text = "Email: a@b.com, SSN: 123-45-6789"
        redacted = scanner.redact(text, pii_types=[PIIType.EMAIL])
        assert "a@b.com" not in redacted
        assert "123-45-6789" in redacted  # SSN not redacted

    def test_scan_batch(self):
        scanner = PIIScanner()
        results = scanner.scan_batch(["no pii here", "email: a@b.com", "clean text"])
        assert len(results) == 3
        assert not results[0].has_pii
        assert results[1].has_pii
        assert not results[2].has_pii

    def test_summary(self):
        scanner = PIIScanner()
        summary = scanner.summary(["a@b.com", "no pii", "123-45-6789"])
        assert summary["total_texts"] == 3
        assert summary["texts_with_pii"] == 2

    def test_confidence_threshold(self):
        scanner = PIIScanner(confidence_threshold=0.99)
        result = scanner.scan("Contact john@example.com")
        # Email pattern has 0.95 confidence, should be filtered at 0.99 threshold
        email_matches = [m for m in result.matches if m.pii_type == PIIType.EMAIL]
        assert len(email_matches) == 0


class TestDifferentialPrivacy:
    """Tests for the DifferentialPrivacy class."""

    def test_laplace_noise_scale(self):
        dp = DifferentialPrivacy(epsilon=1.0, mechanism=NoiseMechanism.LAPLACE)
        scale = dp.compute_noise_scale(sensitivity=1.0)
        assert scale == pytest.approx(1.0)

    def test_gaussian_noise_scale(self):
        dp = DifferentialPrivacy(epsilon=1.0, delta=1e-5, mechanism=NoiseMechanism.GAUSSIAN)
        scale = dp.compute_noise_scale(sensitivity=1.0)
        assert scale > 0

    def test_add_noise_scalar(self):
        dp = DifferentialPrivacy(epsilon=1.0, mechanism=NoiseMechanism.LAPLACE)
        noisy = dp.add_noise(10.0, sensitivity=1.0, seed=42)
        assert isinstance(noisy, float)
        assert noisy != 10.0  # With high probability

    def test_add_noise_array(self):
        dp = DifferentialPrivacy(epsilon=1.0, mechanism=NoiseMechanism.GAUSSIAN)
        arr = np.array([1.0, 2.0, 3.0])
        noisy = dp.add_noise(arr, sensitivity=1.0, seed=42)
        assert noisy.shape == arr.shape
        assert not np.allclose(noisy, arr)  # Noise added

    def test_compute_epsilon(self):
        dp = DifferentialPrivacy(epsilon=1.0, mechanism=NoiseMechanism.LAPLACE)
        eps = dp.compute_epsilon(noise_scale=1.0, sensitivity=1.0)
        assert eps == pytest.approx(1.0)

    def test_get_guarantee(self):
        dp = DifferentialPrivacy(epsilon=2.0, delta=1e-5)
        guarantee = dp.get_guarantee(sensitivity=1.0)
        assert guarantee.epsilon == 2.0
        assert guarantee.noise_scale > 0

    def test_invalid_epsilon(self):
        with pytest.raises(ValueError):
            DifferentialPrivacy(epsilon=-1.0)


class TestPrivacyBudgetTracker:
    """Tests for the PrivacyBudgetTracker."""

    def test_initial_budget(self):
        tracker = PrivacyBudgetTracker(total_epsilon=10.0)
        assert tracker.remaining_epsilon == 10.0
        assert not tracker.is_exhausted

    def test_record_operation(self):
        tracker = PrivacyBudgetTracker(total_epsilon=10.0)
        success = tracker.record_operation("query_1", epsilon=2.0)
        assert success
        assert tracker.spent_epsilon == pytest.approx(2.0)
        assert tracker.remaining_epsilon == pytest.approx(8.0)

    def test_budget_exhaustion(self):
        tracker = PrivacyBudgetTracker(total_epsilon=5.0)
        tracker.record_operation("q1", epsilon=3.0)
        tracker.record_operation("q2", epsilon=2.0)
        assert tracker.is_exhausted
        success = tracker.record_operation("q3", epsilon=1.0)
        assert not success

    def test_status(self):
        tracker = PrivacyBudgetTracker(total_epsilon=10.0)
        tracker.record_operation("q1", epsilon=2.5)
        status = tracker.status()
        assert status["total_epsilon"] == 10.0
        assert status["spent_epsilon"] == pytest.approx(2.5)
        assert status["num_operations"] == 1
