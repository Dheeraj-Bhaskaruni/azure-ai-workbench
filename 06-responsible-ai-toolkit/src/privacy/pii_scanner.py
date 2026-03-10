"""Comprehensive PII (Personally Identifiable Information) scanning and redaction."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class PIIType(str, Enum):
    EMAIL = "email"
    PHONE = "phone"
    SSN = "ssn"
    CREDIT_CARD = "credit_card"
    IP_ADDRESS = "ip_address"
    DATE_OF_BIRTH = "date_of_birth"
    ADDRESS = "address"
    NAME = "name"
    PASSPORT = "passport"
    DRIVER_LICENSE = "driver_license"
    BANK_ACCOUNT = "bank_account"
    URL = "url"
    AWS_KEY = "aws_key"
    API_KEY = "api_key"


@dataclass
class PIIMatch:
    """A single PII detection match."""

    pii_type: PIIType
    text: str
    start: int
    end: int
    confidence: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "pii_type": self.pii_type.value,
            "text": self.text,
            "start": self.start,
            "end": self.end,
            "confidence": round(self.confidence, 4),
        }


@dataclass
class ScanResult:
    """Result of a PII scan on a single text."""

    text: str
    matches: list[PIIMatch] = field(default_factory=list)
    has_pii: bool = False
    pii_types_found: set[PIIType] = field(default_factory=set)

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text[:200],
            "has_pii": self.has_pii,
            "match_count": len(self.matches),
            "pii_types_found": [t.value for t in self.pii_types_found],
            "matches": [m.to_dict() for m in self.matches],
        }


# Comprehensive PII regex patterns
PII_PATTERNS: dict[PIIType, list[tuple[re.Pattern, float]]] = {
    PIIType.EMAIL: [
        (re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b"), 0.95),
    ],
    PIIType.PHONE: [
        (re.compile(r"\b(?:\+1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b"), 0.85),
        (re.compile(r"\b(?:\+\d{1,3}[-.\s]?)?\d{2,4}[-.\s]?\d{3,4}[-.\s]?\d{3,4}\b"), 0.75),
    ],
    PIIType.SSN: [
        (re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), 0.95),
        (re.compile(r"\b\d{9}\b"), 0.3),
    ],
    PIIType.CREDIT_CARD: [
        # Visa
        (re.compile(r"\b4\d{3}[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{4}\b"), 0.9),
        # Mastercard
        (re.compile(r"\b5[1-5]\d{2}[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{4}\b"), 0.9),
        # Amex
        (re.compile(r"\b3[47]\d{2}[-\s]?\d{6}[-\s]?\d{5}\b"), 0.9),
        # Generic
        (re.compile(r"\b\d{4}[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{4}\b"), 0.7),
    ],
    PIIType.IP_ADDRESS: [
        (re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\.){3}(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\b"), 0.9),
        # IPv6 simplified
        (re.compile(r"\b(?:[0-9a-fA-F]{1,4}:){7}[0-9a-fA-F]{1,4}\b"), 0.85),
    ],
    PIIType.DATE_OF_BIRTH: [
        (re.compile(r"\b(?:0[1-9]|1[0-2])[/\-.](?:0[1-9]|[12]\d|3[01])[/\-.](?:19|20)\d{2}\b"), 0.8),
        (re.compile(r"\b(?:19|20)\d{2}[/\-.](?:0[1-9]|1[0-2])[/\-.](?:0[1-9]|[12]\d|3[01])\b"), 0.8),
    ],
    PIIType.PASSPORT: [
        (re.compile(r"\b[A-Z]{1,2}\d{6,9}\b"), 0.5),
    ],
    PIIType.BANK_ACCOUNT: [
        (re.compile(r"\b\d{8,17}\b"), 0.2),
    ],
    PIIType.URL: [
        (re.compile(r"https?://[^\s<>\"']+"), 0.9),
    ],
    PIIType.AWS_KEY: [
        (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), 0.98),
    ],
    PIIType.API_KEY: [
        (re.compile(r"\b(?:sk|pk|api)[_-][a-zA-Z0-9]{20,}\b"), 0.9),
        (re.compile(r"\b[a-f0-9]{32,64}\b"), 0.3),
    ],
}


class PIIScanner:
    """Scan text for personally identifiable information (PII).

    Supports comprehensive PII patterns including emails, phone numbers,
    SSNs, credit cards, IP addresses, and more.
    """

    def __init__(
        self,
        pii_types: list[PIIType] | None = None,
        confidence_threshold: float = 0.5,
        custom_patterns: dict[str, tuple[re.Pattern, float]] | None = None,
    ) -> None:
        """
        Args:
            pii_types: PII types to scan for. None means all.
            confidence_threshold: Minimum confidence to report a match.
            custom_patterns: Additional custom patterns.
        """
        self.pii_types = pii_types or list(PIIType)
        self.confidence_threshold = confidence_threshold
        self.custom_patterns = custom_patterns or {}

    def scan(self, text: str) -> ScanResult:
        """Scan text for PII.

        Args:
            text: Input text to scan.

        Returns:
            ScanResult with all detected PII matches.
        """
        result = ScanResult(text=text)
        seen_spans: set[tuple[int, int]] = set()

        for pii_type in self.pii_types:
            patterns = PII_PATTERNS.get(pii_type, [])
            for pattern, confidence in patterns:
                if confidence < self.confidence_threshold:
                    continue
                for match in pattern.finditer(text):
                    span = (match.start(), match.end())
                    if span in seen_spans:
                        continue
                    seen_spans.add(span)
                    result.matches.append(
                        PIIMatch(
                            pii_type=pii_type,
                            text=match.group(),
                            start=match.start(),
                            end=match.end(),
                            confidence=confidence,
                        )
                    )
                    result.pii_types_found.add(pii_type)

        # Check custom patterns
        for name, (pattern, confidence) in self.custom_patterns.items():
            if confidence < self.confidence_threshold:
                continue
            for match in pattern.finditer(text):
                span = (match.start(), match.end())
                if span in seen_spans:
                    continue
                seen_spans.add(span)
                result.matches.append(
                    PIIMatch(
                        pii_type=PIIType.NAME,  # Use NAME as fallback for custom
                        text=match.group(),
                        start=match.start(),
                        end=match.end(),
                        confidence=confidence,
                    )
                )

        result.has_pii = len(result.matches) > 0
        result.matches.sort(key=lambda m: m.start)
        return result

    def scan_batch(self, texts: list[str]) -> list[ScanResult]:
        """Scan multiple texts for PII.

        Args:
            texts: List of texts to scan.

        Returns:
            List of ScanResult objects.
        """
        return [self.scan(t) for t in texts]

    def redact(
        self,
        text: str,
        replacement: str | None = None,
        redaction_char: str = "*",
        pii_types: list[PIIType] | None = None,
    ) -> str:
        """Redact PII from text.

        Args:
            text: Input text.
            replacement: Fixed replacement string. If None, uses masked format.
            redaction_char: Character used for masking.
            pii_types: Only redact specific PII types. None means all.

        Returns:
            Redacted text.
        """
        result = self.scan(text)
        if not result.matches:
            return text

        # Filter by requested types
        matches = result.matches
        if pii_types:
            matches = [m for m in matches if m.pii_type in pii_types]

        # Sort by position (reverse) to replace from end to start
        matches.sort(key=lambda m: m.start, reverse=True)

        redacted = text
        for match in matches:
            if replacement:
                repl = replacement
            else:
                repl = f"[{match.pii_type.value.upper()}: {redaction_char * len(match.text)}]"
            redacted = redacted[: match.start] + repl + redacted[match.end :]

        return redacted

    def summary(self, texts: list[str]) -> dict[str, Any]:
        """Generate a summary of PII found across multiple texts.

        Args:
            texts: Texts to scan.

        Returns:
            Summary dict with PII type counts and statistics.
        """
        results = self.scan_batch(texts)
        type_counts: dict[str, int] = {}
        total_pii = 0
        texts_with_pii = 0

        for result in results:
            if result.has_pii:
                texts_with_pii += 1
            total_pii += len(result.matches)
            for match in result.matches:
                key = match.pii_type.value
                type_counts[key] = type_counts.get(key, 0) + 1

        return {
            "total_texts": len(texts),
            "texts_with_pii": texts_with_pii,
            "pii_rate": texts_with_pii / len(texts) if texts else 0.0,
            "total_pii_instances": total_pii,
            "by_type": type_counts,
        }
