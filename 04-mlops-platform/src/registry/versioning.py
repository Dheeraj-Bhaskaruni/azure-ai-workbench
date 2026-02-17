"""
Semantic versioning utilities for model versions.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from typing import Optional


class BumpType(str, Enum):
    MAJOR = "major"
    MINOR = "minor"
    PATCH = "patch"


@dataclass(frozen=True, order=True)
class SemanticVersion:
    """Represents a semantic version (major.minor.patch[-prerelease][+build])."""
    major: int
    minor: int
    patch: int
    prerelease: Optional[str] = None
    build: Optional[str] = None

    _PATTERN = re.compile(
        r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)"
        r"(?:-(?P<prerelease>[0-9A-Za-z\-.]+))?"
        r"(?:\+(?P<build>[0-9A-Za-z\-.]+))?$"
    )

    @classmethod
    def parse(cls, version_str: str) -> SemanticVersion:
        """Parse a version string into a SemanticVersion."""
        match = cls._PATTERN.match(version_str.strip())
        if not match:
            raise ValueError(f"Invalid semantic version: {version_str}")
        return cls(
            major=int(match.group("major")),
            minor=int(match.group("minor")),
            patch=int(match.group("patch")),
            prerelease=match.group("prerelease"),
            build=match.group("build"),
        )

    def __str__(self) -> str:
        version = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            version += f"-{self.prerelease}"
        if self.build:
            version += f"+{self.build}"
        return version

    def bump(self, bump_type: BumpType) -> SemanticVersion:
        """Return a new version with the specified component bumped."""
        if bump_type == BumpType.MAJOR:
            return SemanticVersion(self.major + 1, 0, 0)
        elif bump_type == BumpType.MINOR:
            return SemanticVersion(self.major, self.minor + 1, 0)
        else:
            return SemanticVersion(self.major, self.minor, self.patch + 1)

    def with_prerelease(self, prerelease: str) -> SemanticVersion:
        """Return a new version with a prerelease tag."""
        return SemanticVersion(self.major, self.minor, self.patch, prerelease=prerelease, build=self.build)

    def with_build(self, build: str) -> SemanticVersion:
        """Return a new version with build metadata."""
        return SemanticVersion(self.major, self.minor, self.patch, prerelease=self.prerelease, build=build)

    @property
    def is_prerelease(self) -> bool:
        return self.prerelease is not None

    @property
    def is_stable(self) -> bool:
        return self.major > 0 and not self.is_prerelease


class VersionManager:
    """Manages version sequences for models."""

    def __init__(self) -> None:
        self._versions: dict[str, list[SemanticVersion]] = {}

    def register_version(self, model_name: str, version: str | SemanticVersion) -> SemanticVersion:
        """Register a new version for a model."""
        if isinstance(version, str):
            version = SemanticVersion.parse(version)

        if model_name not in self._versions:
            self._versions[model_name] = []

        if version in self._versions[model_name]:
            raise ValueError(f"Version {version} already exists for model {model_name}")

        self._versions[model_name].append(version)
        self._versions[model_name].sort()
        return version

    def get_latest(self, model_name: str, stable_only: bool = False) -> Optional[SemanticVersion]:
        """Get the latest version for a model."""
        versions = self._versions.get(model_name, [])
        if stable_only:
            versions = [v for v in versions if v.is_stable]
        return versions[-1] if versions else None

    def get_next_version(self, model_name: str, bump_type: BumpType = BumpType.PATCH) -> SemanticVersion:
        """Get the next version based on the latest and bump type."""
        latest = self.get_latest(model_name)
        if latest is None:
            return SemanticVersion(1, 0, 0) if bump_type == BumpType.MAJOR else SemanticVersion(0, 1, 0)
        return latest.bump(bump_type)

    def list_versions(self, model_name: str) -> list[SemanticVersion]:
        """List all versions for a model in sorted order."""
        return sorted(self._versions.get(model_name, []))

    def version_exists(self, model_name: str, version: str | SemanticVersion) -> bool:
        """Check if a version exists."""
        if isinstance(version, str):
            version = SemanticVersion.parse(version)
        return version in self._versions.get(model_name, [])

    def get_version_history(self, model_name: str) -> list[dict[str, str]]:
        """Get version history with change type annotations."""
        versions = self.list_versions(model_name)
        history: list[dict[str, str]] = []
        for i, version in enumerate(versions):
            change_type = "initial"
            if i > 0:
                prev = versions[i - 1]
                if version.major > prev.major:
                    change_type = "major"
                elif version.minor > prev.minor:
                    change_type = "minor"
                else:
                    change_type = "patch"
            history.append({"version": str(version), "change_type": change_type})
        return history


def is_compatible(version: SemanticVersion, constraint: str) -> bool:
    """
    Check version compatibility with a constraint string.
    Supports: ^1.2.3 (compatible), ~1.2.3 (approx), >=1.2.3, ==1.2.3
    """
    constraint = constraint.strip()

    if constraint.startswith("^"):
        # Compatible: same major, >= minor.patch
        target = SemanticVersion.parse(constraint[1:])
        return version.major == target.major and version >= target

    if constraint.startswith("~"):
        # Approximately: same major.minor, >= patch
        target = SemanticVersion.parse(constraint[1:])
        return version.major == target.major and version.minor == target.minor and version.patch >= target.patch

    if constraint.startswith(">="):
        target = SemanticVersion.parse(constraint[2:])
        return version >= target

    if constraint.startswith("<="):
        target = SemanticVersion.parse(constraint[2:])
        return version <= target

    if constraint.startswith("=="):
        target = SemanticVersion.parse(constraint[2:])
        return version == target

    if constraint.startswith(">"):
        target = SemanticVersion.parse(constraint[1:])
        return version > target

    if constraint.startswith("<"):
        target = SemanticVersion.parse(constraint[1:])
        return version < target

    # Exact match
    target = SemanticVersion.parse(constraint)
    return version == target
