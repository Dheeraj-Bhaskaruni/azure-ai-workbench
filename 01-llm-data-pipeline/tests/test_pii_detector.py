"""Tests for PII detection and redaction."""

from src.processing.pii_detector import PIIDetector, PIIType


def test_detect_email():
    detector = PIIDetector()
    entities = detector.detect("Contact me at john@example.com for details.")
    assert any(e.pii_type == PIIType.EMAIL for e in entities)
    assert any("john@example.com" in e.value for e in entities)


def test_detect_phone():
    detector = PIIDetector()
    entities = detector.detect("Call us at 555-123-4567 today.")
    assert any(e.pii_type == PIIType.PHONE for e in entities)


def test_detect_ssn():
    detector = PIIDetector()
    entities = detector.detect("SSN: 123-45-6789")
    assert any(e.pii_type == PIIType.SSN for e in entities)


def test_detect_credit_card():
    detector = PIIDetector()
    entities = detector.detect("Card: 4111-1111-1111-1111")
    assert any(e.pii_type == PIIType.CREDIT_CARD for e in entities)


def test_detect_ip():
    detector = PIIDetector()
    entities = detector.detect("Server IP: 192.168.1.100")
    assert any(e.pii_type == PIIType.IP_ADDRESS for e in entities)


def test_redact():
    detector = PIIDetector()
    text = "Email me at john@example.com"
    redacted = detector.redact(text)
    assert "john@example.com" not in redacted
    assert "[EMAIL]" in redacted


def test_no_pii():
    detector = PIIDetector()
    entities = detector.detect("This text has no personal information.")
    assert len(entities) == 0


def test_report():
    detector = PIIDetector()
    report = detector.get_report("Email: a@b.com, Phone: 555-123-4567")
    assert report.has_pii
    assert report.total_entities >= 2
