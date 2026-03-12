"""Tests for the toxicity module."""

from __future__ import annotations

import pytest

from src.toxicity.custom_rules import RuleAction, RuleBasedFilter


class TestRuleBasedFilter:
    """Tests for the RuleBasedFilter class."""

    def test_empty_filter_allows_all(self):
        f = RuleBasedFilter()
        result = f.check("Hello world")
        assert not result.is_blocked
        assert not result.is_flagged
        assert result.action == RuleAction.ALLOW

    def test_blocklist_blocks_text(self):
        f = RuleBasedFilter()
        f.add_blocklist(["badword"])
        result = f.check("This contains badword in it")
        assert result.is_blocked
        assert len(result.matches) == 1
        assert result.matches[0].matched_text == "badword"

    def test_blocklist_case_insensitive(self):
        f = RuleBasedFilter()
        f.add_blocklist(["BadWord"])
        result = f.check("this contains BADWORD here")
        assert result.is_blocked

    def test_allowlist_overrides_blocklist(self):
        f = RuleBasedFilter()
        f.add_blocklist(["badword"])
        f.add_allowlist(["not a badword"])
        result = f.check("This is not a badword case")
        # "badword" within "not a badword" should be allowed
        assert not result.is_blocked

    def test_regex_rule_flag(self):
        f = RuleBasedFilter()
        f.add_regex_rule("email", r"\b\S+@\S+\.\S+\b", RuleAction.FLAG)
        result = f.check("Contact me at user@example.com")
        assert result.is_flagged
        assert not result.is_blocked

    def test_blocklist_flag_action(self):
        f = RuleBasedFilter()
        f.add_blocklist(["suspicious"], action=RuleAction.FLAG)
        result = f.check("This is suspicious")
        assert result.is_flagged
        assert not result.is_blocked

    def test_redact(self):
        f = RuleBasedFilter()
        f.add_blocklist(["secret"])
        redacted = f.redact("The secret is here")
        assert "secret" not in redacted
        assert "[REDACTED]" in redacted

    def test_batch_check(self):
        f = RuleBasedFilter()
        f.add_blocklist(["bad"])
        results = f.check_batch(["good text", "bad text", "another good one"])
        assert len(results) == 3
        assert not results[0].is_blocked
        assert results[1].is_blocked
        assert not results[2].is_blocked

    def test_multiple_matches(self):
        f = RuleBasedFilter()
        f.add_blocklist(["bad", "evil"])
        result = f.check("This is bad and evil")
        assert result.is_blocked
        assert len(result.matches) == 2
