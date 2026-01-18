"""Dataset compliance checking for GDPR, CCPA, and other regulations."""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from src.config.logging_config import get_logger
from src.processing.pii_detector import PIIDetector

logger = get_logger(__name__)


class ComplianceStatus(str, Enum):
    PASS = "pass"
    FAIL = "fail"
    WARNING = "warning"


@dataclass
class CheckResult:
    """Result of a single compliance check."""

    check_name: str
    status: ComplianceStatus
    message: str
    flagged_indices: list[int] = field(default_factory=list)


@dataclass
class ComplianceReport:
    """Full compliance report for a dataset."""

    checks: list[CheckResult]
    overall_status: ComplianceStatus
    total_records: int
    flagged_records: int

    @property
    def passed(self) -> bool:
        return self.overall_status == ComplianceStatus.PASS


class ComplianceChecker:
    """Check datasets against compliance rules."""

    def __init__(self) -> None:
        self._pii_detector = PIIDetector()

    def check_pii_removed(self, texts: list[str]) -> CheckResult:
        """Verify PII has been properly redacted from dataset."""
        flagged = []
        for i, text in enumerate(texts):
            entities = self._pii_detector.detect(text)
            if entities:
                flagged.append(i)
        status = ComplianceStatus.PASS if not flagged else ComplianceStatus.FAIL
        return CheckResult(
            check_name="pii_removed",
            status=status,
            message=f"{len(flagged)}/{len(texts)} records contain PII",
            flagged_indices=flagged,
        )

    def check_consent_flags(
        self, records: list[dict[str, Any]], consent_field: str = "consent"
    ) -> CheckResult:
        """Check that all records have consent flags set."""
        flagged = [i for i, r in enumerate(records) if not r.get(consent_field, False)]
        status = ComplianceStatus.PASS if not flagged else ComplianceStatus.FAIL
        return CheckResult(
            check_name="consent_flags",
            status=status,
            message=f"{len(flagged)}/{len(records)} records missing consent",
            flagged_indices=flagged,
        )

    def check_data_retention(
        self, records: list[dict[str, Any]], max_age_days: int = 365, date_field: str = "created_at"
    ) -> CheckResult:
        """Check data retention policy compliance."""
        from datetime import datetime, timedelta

        cutoff = datetime.utcnow() - timedelta(days=max_age_days)
        flagged = []
        for i, r in enumerate(records):
            date_val = r.get(date_field)
            if date_val and isinstance(date_val, datetime) and date_val < cutoff:
                flagged.append(i)
        status = ComplianceStatus.PASS if not flagged else ComplianceStatus.WARNING
        return CheckResult(
            check_name="data_retention",
            status=status,
            message=f"{len(flagged)}/{len(records)} records exceed retention period",
            flagged_indices=flagged,
        )

    def check_geographic_restrictions(
        self, records: list[dict[str, Any]], allowed_regions: list[str], region_field: str = "region"
    ) -> CheckResult:
        """Check geographic data restriction compliance."""
        flagged = [
            i for i, r in enumerate(records)
            if r.get(region_field) and r[region_field] not in allowed_regions
        ]
        status = ComplianceStatus.PASS if not flagged else ComplianceStatus.FAIL
        return CheckResult(
            check_name="geographic_restrictions",
            status=status,
            message=f"{len(flagged)}/{len(records)} records from restricted regions",
            flagged_indices=flagged,
        )

    def run_all_checks(
        self,
        texts: list[str],
        records: list[dict[str, Any]] | None = None,
        allowed_regions: list[str] | None = None,
    ) -> ComplianceReport:
        """Run all applicable compliance checks."""
        checks = [self.check_pii_removed(texts)]

        if records:
            checks.append(self.check_consent_flags(records))
            checks.append(self.check_data_retention(records))
            if allowed_regions:
                checks.append(self.check_geographic_restrictions(records, allowed_regions))

        has_fail = any(c.status == ComplianceStatus.FAIL for c in checks)
        has_warn = any(c.status == ComplianceStatus.WARNING for c in checks)
        overall = ComplianceStatus.FAIL if has_fail else (ComplianceStatus.WARNING if has_warn else ComplianceStatus.PASS)

        all_flagged = set()
        for c in checks:
            all_flagged.update(c.flagged_indices)

        report = ComplianceReport(
            checks=checks,
            overall_status=overall,
            total_records=len(texts),
            flagged_records=len(all_flagged),
        )
        logger.info("compliance_check", status=overall.value, flagged=report.flagged_records)
        return report
