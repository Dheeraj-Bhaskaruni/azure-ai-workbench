"""Rule-based toxicity filtering with blocklist, allowlist, and regex patterns."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class RuleAction(str, Enum):
    BLOCK = "block"
    FLAG = "flag"
    ALLOW = "allow"


@dataclass
class RuleMatch:
    """Represents a single rule match."""

    rule_name: str
    action: RuleAction
    matched_text: str
    pattern: str
    position: tuple[int, int] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_name": self.rule_name,
            "action": self.action.value,
            "matched_text": self.matched_text,
            "pattern": self.pattern,
            "position": self.position,
        }


@dataclass
class FilterResult:
    """Result of running all rules against a text."""

    text: str
    is_blocked: bool
    is_flagged: bool
    matches: list[RuleMatch] = field(default_factory=list)

    @property
    def action(self) -> RuleAction:
        if self.is_blocked:
            return RuleAction.BLOCK
        if self.is_flagged:
            return RuleAction.FLAG
        return RuleAction.ALLOW

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text[:200],
            "is_blocked": self.is_blocked,
            "is_flagged": self.is_flagged,
            "action": self.action.value,
            "matches": [m.to_dict() for m in self.matches],
        }


@dataclass
class Rule:
    """A single filtering rule."""

    name: str
    pattern: str
    action: RuleAction = RuleAction.BLOCK
    case_sensitive: bool = False
    is_regex: bool = False

    def compile(self) -> re.Pattern:
        flags = 0 if self.case_sensitive else re.IGNORECASE
        if self.is_regex:
            return re.compile(self.pattern, flags)
        return re.compile(re.escape(self.pattern), flags)


class RuleBasedFilter:
    """Filter text using blocklists, allowlists, and regex patterns.

    Rules are evaluated in order: allowlist first, then blocklist, then regex.
    """

    def __init__(self) -> None:
        self._blocklist: list[Rule] = []
        self._allowlist: list[Rule] = []
        self._regex_rules: list[Rule] = []
        self._compiled: dict[str, re.Pattern] = {}

    def add_blocklist(
        self,
        words: list[str],
        action: RuleAction = RuleAction.BLOCK,
        case_sensitive: bool = False,
    ) -> None:
        """Add words to the blocklist.

        Args:
            words: List of words/phrases to block.
            action: Action to take on match (BLOCK or FLAG).
            case_sensitive: Whether matching is case-sensitive.
        """
        for word in words:
            rule = Rule(
                name=f"blocklist:{word[:30]}",
                pattern=word,
                action=action,
                case_sensitive=case_sensitive,
                is_regex=False,
            )
            self._blocklist.append(rule)
            self._compiled[rule.name] = rule.compile()

    def add_allowlist(self, words: list[str], case_sensitive: bool = False) -> None:
        """Add words to the allowlist. Allowlisted text is never blocked.

        Args:
            words: List of allowed words/phrases.
            case_sensitive: Whether matching is case-sensitive.
        """
        for word in words:
            rule = Rule(
                name=f"allowlist:{word[:30]}",
                pattern=word,
                action=RuleAction.ALLOW,
                case_sensitive=case_sensitive,
                is_regex=False,
            )
            self._allowlist.append(rule)
            self._compiled[rule.name] = rule.compile()

    def add_regex_rule(
        self,
        name: str,
        pattern: str,
        action: RuleAction = RuleAction.BLOCK,
        case_sensitive: bool = False,
    ) -> None:
        """Add a regex-based rule.

        Args:
            name: Human-readable rule name.
            pattern: Regular expression pattern.
            action: Action to take on match.
            case_sensitive: Whether regex is case-sensitive.
        """
        rule = Rule(
            name=f"regex:{name}",
            pattern=pattern,
            action=action,
            case_sensitive=case_sensitive,
            is_regex=True,
        )
        self._regex_rules.append(rule)
        self._compiled[rule.name] = rule.compile()

    def _find_matches(self, text: str, rules: list[Rule]) -> list[RuleMatch]:
        """Find all matches for a set of rules."""
        matches: list[RuleMatch] = []
        for rule in rules:
            compiled = self._compiled[rule.name]
            for m in compiled.finditer(text):
                matches.append(
                    RuleMatch(
                        rule_name=rule.name,
                        action=rule.action,
                        matched_text=m.group(),
                        pattern=rule.pattern,
                        position=(m.start(), m.end()),
                    )
                )
        return matches

    def check(self, text: str) -> FilterResult:
        """Check text against all rules.

        The evaluation order is:
        1. Allowlist matches suppress blocking for those substrings.
        2. Blocklist matches trigger BLOCK/FLAG actions.
        3. Regex rules trigger BLOCK/FLAG actions.

        Args:
            text: Input text to check.

        Returns:
            FilterResult with match details and action.
        """
        allow_matches = self._find_matches(text, self._allowlist)
        allowed_spans: set[tuple[int, int]] = set()
        for m in allow_matches:
            if m.position:
                allowed_spans.add(m.position)

        all_matches: list[RuleMatch] = []
        is_blocked = False
        is_flagged = False

        # Check blocklist
        block_matches = self._find_matches(text, self._blocklist)
        for m in block_matches:
            # Skip if the match falls within an allowlisted span
            if m.position and any(
                a_start <= m.position[0] and m.position[1] <= a_end
                for a_start, a_end in allowed_spans
            ):
                continue
            all_matches.append(m)
            if m.action == RuleAction.BLOCK:
                is_blocked = True
            elif m.action == RuleAction.FLAG:
                is_flagged = True

        # Check regex rules
        regex_matches = self._find_matches(text, self._regex_rules)
        for m in regex_matches:
            if m.position and any(
                a_start <= m.position[0] and m.position[1] <= a_end
                for a_start, a_end in allowed_spans
            ):
                continue
            all_matches.append(m)
            if m.action == RuleAction.BLOCK:
                is_blocked = True
            elif m.action == RuleAction.FLAG:
                is_flagged = True

        return FilterResult(
            text=text,
            is_blocked=is_blocked,
            is_flagged=is_flagged,
            matches=all_matches,
        )

    def check_batch(self, texts: list[str]) -> list[FilterResult]:
        """Check multiple texts against all rules.

        Args:
            texts: List of input texts.

        Returns:
            List of FilterResult objects.
        """
        return [self.check(t) for t in texts]

    def redact(self, text: str, replacement: str = "[REDACTED]") -> str:
        """Redact blocked content from text.

        Args:
            text: Input text.
            replacement: String to replace matched content with.

        Returns:
            Text with blocked content replaced.
        """
        result = self.check(text)
        if not result.matches:
            return text

        # Sort matches by position (reverse) to replace from end to start
        positioned = [m for m in result.matches if m.position and m.action == RuleAction.BLOCK]
        positioned.sort(key=lambda m: m.position[0], reverse=True)

        redacted = text
        for m in positioned:
            start, end = m.position  # type: ignore[misc]
            redacted = redacted[:start] + replacement + redacted[end:]

        return redacted
