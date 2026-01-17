"""PII detection and redaction using regex patterns and presidio."""

import re
from dataclasses import dataclass
from enum import Enum

from src.config.logging_config import get_logger

logger = get_logger(__name__)


class PIIType(str, Enum):
    EMAIL = "EMAIL"
    PHONE = "PHONE"
    SSN = "SSN"
    CREDIT_CARD = "CREDIT_CARD"
    IP_ADDRESS = "IP_ADDRESS"
    NAME = "NAME"
    ADDRESS = "ADDRESS"


@dataclass
class PIIEntity:
    """A detected PII entity."""

    pii_type: PIIType
    value: str
    start: int
    end: int
    confidence: float


@dataclass
class PIIReport:
    """Summary of PII detection results."""

    total_entities: int
    entities_by_type: dict[str, int]
    has_pii: bool


PATTERNS: dict[PIIType, re.Pattern] = {
    PIIType.EMAIL: re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b"),
    PIIType.PHONE: re.compile(
        r"(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b"
    ),
    PIIType.SSN: re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    PIIType.CREDIT_CARD: re.compile(
        r"\b(?:\d{4}[-\s]?){3}\d{4}\b"
    ),
    PIIType.IP_ADDRESS: re.compile(
        r"\b(?:\d{1,3}\.){3}\d{1,3}\b"
    ),
}


class PIIDetector:
    """Detect and redact PII from text using regex patterns."""

    def __init__(
        self,
        patterns: dict[PIIType, re.Pattern] | None = None,
        use_presidio: bool = False,
    ) -> None:
        self.patterns = patterns or PATTERNS
        self.use_presidio = use_presidio
        self._analyzer = None
        if use_presidio:
            self._init_presidio()

    def _init_presidio(self) -> None:
        try:
            from presidio_analyzer import AnalyzerEngine
            self._analyzer = AnalyzerEngine()
        except ImportError:
            logger.warning("presidio_not_available", msg="Falling back to regex-only")
            self.use_presidio = False

    def detect(self, text: str) -> list[PIIEntity]:
        """Detect all PII entities in text."""
        entities: list[PIIEntity] = []

        for pii_type, pattern in self.patterns.items():
            for match in pattern.finditer(text):
                entities.append(PIIEntity(
                    pii_type=pii_type,
                    value=match.group(),
                    start=match.start(),
                    end=match.end(),
                    confidence=0.95,
                ))

        if self.use_presidio and self._analyzer:
            results = self._analyzer.analyze(text=text, language="en")
            for result in results:
                pii_type_map = {
                    "PERSON": PIIType.NAME,
                    "EMAIL_ADDRESS": PIIType.EMAIL,
                    "PHONE_NUMBER": PIIType.PHONE,
                    "LOCATION": PIIType.ADDRESS,
                    "CREDIT_CARD": PIIType.CREDIT_CARD,
                    "US_SSN": PIIType.SSN,
                    "IP_ADDRESS": PIIType.IP_ADDRESS,
                }
                mapped_type = pii_type_map.get(result.entity_type)
                if mapped_type:
                    entities.append(PIIEntity(
                        pii_type=mapped_type,
                        value=text[result.start:result.end],
                        start=result.start,
                        end=result.end,
                        confidence=result.score,
                    ))

        # Deduplicate overlapping entities (keep highest confidence)
        entities.sort(key=lambda e: (-e.confidence, e.start))
        filtered: list[PIIEntity] = []
        occupied: set[int] = set()
        for entity in entities:
            positions = set(range(entity.start, entity.end))
            if not positions & occupied:
                filtered.append(entity)
                occupied |= positions

        return sorted(filtered, key=lambda e: e.start)

    def redact(self, text: str, entities: list[PIIEntity] | None = None) -> str:
        """Redact PII entities from text."""
        if entities is None:
            entities = self.detect(text)
        result = list(text)
        for entity in sorted(entities, key=lambda e: e.start, reverse=True):
            replacement = f"[{entity.pii_type.value}]"
            result[entity.start:entity.end] = list(replacement)
        return "".join(result)

    def get_report(self, text: str) -> PIIReport:
        """Generate a PII detection report."""
        entities = self.detect(text)
        by_type: dict[str, int] = {}
        for entity in entities:
            by_type[entity.pii_type.value] = by_type.get(entity.pii_type.value, 0) + 1
        return PIIReport(
            total_entities=len(entities),
            entities_by_type=by_type,
            has_pii=len(entities) > 0,
        )

    def detect_batch(self, texts: list[str]) -> list[list[PIIEntity]]:
        """Detect PII in a batch of texts."""
        results = [self.detect(text) for text in texts]
        total = sum(len(r) for r in results)
        logger.info("pii_batch_scan", texts=len(texts), entities_found=total)
        return results
