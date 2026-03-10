"""Differential privacy utilities: epsilon computation, noise calibration, privacy budget tracking."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np

from src.config.logging_config import get_logger

logger = get_logger(__name__)


class NoiseMechanism(str, Enum):
    LAPLACE = "laplace"
    GAUSSIAN = "gaussian"


@dataclass
class PrivacyBudgetEntry:
    """A single entry in the privacy budget ledger."""

    operation: str
    epsilon: float
    delta: float
    mechanism: NoiseMechanism
    timestamp: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "operation": self.operation,
            "epsilon": round(self.epsilon, 6),
            "delta": round(self.delta, 10),
            "mechanism": self.mechanism.value,
        }


@dataclass
class PrivacyGuarantee:
    """The privacy guarantee provided by a mechanism."""

    epsilon: float
    delta: float
    mechanism: NoiseMechanism
    noise_scale: float
    sensitivity: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "epsilon": round(self.epsilon, 6),
            "delta": round(self.delta, 10),
            "mechanism": self.mechanism.value,
            "noise_scale": round(self.noise_scale, 6),
            "sensitivity": round(self.sensitivity, 6),
        }

    @property
    def description(self) -> str:
        return (
            f"({self.epsilon:.4f}, {self.delta:.2e})-differential privacy "
            f"via {self.mechanism.value} mechanism "
            f"with noise scale {self.noise_scale:.4f}"
        )


class DifferentialPrivacy:
    """Differential privacy utilities for data analysis and model training.

    Provides epsilon computation, noise calibration, and privacy budget management.
    """

    def __init__(
        self,
        epsilon: float = 1.0,
        delta: float = 1e-5,
        mechanism: NoiseMechanism = NoiseMechanism.GAUSSIAN,
    ) -> None:
        """
        Args:
            epsilon: Privacy budget parameter (lower = more private).
            delta: Probability of privacy breach (for Gaussian mechanism).
            mechanism: Noise mechanism to use.
        """
        if epsilon <= 0:
            raise ValueError("Epsilon must be positive.")
        if delta < 0 or delta >= 1:
            raise ValueError("Delta must be in [0, 1).")

        self.epsilon = epsilon
        self.delta = delta
        self.mechanism = mechanism

    def compute_noise_scale(
        self,
        sensitivity: float,
        epsilon: float | None = None,
        delta: float | None = None,
    ) -> float:
        """Compute the noise scale needed for a given privacy guarantee.

        Args:
            sensitivity: The sensitivity of the query (L1 for Laplace, L2 for Gaussian).
            epsilon: Privacy parameter. Uses default if None.
            delta: Failure probability. Uses default if None.

        Returns:
            The noise scale (sigma for Gaussian, b for Laplace).
        """
        eps = epsilon or self.epsilon
        delt = delta or self.delta

        if self.mechanism == NoiseMechanism.LAPLACE:
            # Laplace: scale = sensitivity / epsilon
            return sensitivity / eps
        else:
            # Gaussian: sigma = sensitivity * sqrt(2 * ln(1.25 / delta)) / epsilon
            return sensitivity * math.sqrt(2 * math.log(1.25 / delt)) / eps

    def add_noise(
        self,
        value: float | np.ndarray,
        sensitivity: float,
        epsilon: float | None = None,
        seed: int | None = None,
    ) -> float | np.ndarray:
        """Add calibrated noise to a value or array.

        Args:
            value: The true value(s) to protect.
            sensitivity: Query sensitivity.
            epsilon: Privacy parameter override.
            seed: Random seed for reproducibility.

        Returns:
            Noisy value(s) with differential privacy guarantee.
        """
        rng = np.random.default_rng(seed)
        scale = self.compute_noise_scale(sensitivity, epsilon)

        if self.mechanism == NoiseMechanism.LAPLACE:
            if isinstance(value, np.ndarray):
                noise = rng.laplace(0, scale, value.shape)
            else:
                noise = rng.laplace(0, scale)
        else:
            if isinstance(value, np.ndarray):
                noise = rng.normal(0, scale, value.shape)
            else:
                noise = rng.normal(0, scale)

        return value + noise

    def compute_epsilon(
        self,
        noise_scale: float,
        sensitivity: float,
        delta: float | None = None,
    ) -> float:
        """Compute the epsilon given noise scale and sensitivity.

        Args:
            noise_scale: Applied noise scale.
            sensitivity: Query sensitivity.
            delta: Failure probability.

        Returns:
            The achieved epsilon.
        """
        delt = delta or self.delta

        if self.mechanism == NoiseMechanism.LAPLACE:
            return sensitivity / noise_scale
        else:
            return sensitivity * math.sqrt(2 * math.log(1.25 / delt)) / noise_scale

    def get_guarantee(self, sensitivity: float) -> PrivacyGuarantee:
        """Get the full privacy guarantee for a query with given sensitivity.

        Args:
            sensitivity: Query sensitivity.

        Returns:
            PrivacyGuarantee with all parameters.
        """
        scale = self.compute_noise_scale(sensitivity)
        return PrivacyGuarantee(
            epsilon=self.epsilon,
            delta=self.delta,
            mechanism=self.mechanism,
            noise_scale=scale,
            sensitivity=sensitivity,
        )


class PrivacyBudgetTracker:
    """Track cumulative privacy budget across multiple operations.

    Uses basic composition (sum of epsilons) and advanced composition
    (tighter bounds for multiple queries).
    """

    def __init__(
        self,
        total_epsilon: float = 10.0,
        total_delta: float = 1e-5,
    ) -> None:
        """
        Args:
            total_epsilon: Maximum total privacy budget.
            total_delta: Maximum total failure probability.
        """
        self.total_epsilon = total_epsilon
        self.total_delta = total_delta
        self.ledger: list[PrivacyBudgetEntry] = []

    @property
    def spent_epsilon(self) -> float:
        """Total epsilon spent (basic composition)."""
        return sum(e.epsilon for e in self.ledger)

    @property
    def spent_delta(self) -> float:
        """Total delta spent (basic composition)."""
        return sum(e.delta for e in self.ledger)

    @property
    def remaining_epsilon(self) -> float:
        return max(0.0, self.total_epsilon - self.spent_epsilon)

    @property
    def remaining_delta(self) -> float:
        return max(0.0, self.total_delta - self.spent_delta)

    @property
    def is_exhausted(self) -> bool:
        return self.spent_epsilon >= self.total_epsilon or self.spent_delta >= self.total_delta

    def advanced_composition_epsilon(self) -> float:
        """Compute tighter epsilon bound using advanced composition theorem.

        Uses the strong composition theorem:
        total_eps <= sqrt(2k * ln(1/delta')) * max_eps + k * max_eps * (e^max_eps - 1)

        Returns:
            Tighter epsilon bound.
        """
        if not self.ledger:
            return 0.0

        k = len(self.ledger)
        max_eps = max(e.epsilon for e in self.ledger)
        delta_prime = self.total_delta / 2

        if delta_prime <= 0 or max_eps <= 0:
            return self.spent_epsilon

        advanced_eps = (
            math.sqrt(2 * k * math.log(1.0 / delta_prime)) * max_eps
            + k * max_eps * (math.exp(max_eps) - 1)
        )
        return min(advanced_eps, self.spent_epsilon)

    def record_operation(
        self,
        operation: str,
        epsilon: float,
        delta: float = 0.0,
        mechanism: NoiseMechanism = NoiseMechanism.GAUSSIAN,
    ) -> bool:
        """Record a privacy-consuming operation.

        Args:
            operation: Description of the operation.
            epsilon: Epsilon consumed.
            delta: Delta consumed.
            mechanism: Noise mechanism used.

        Returns:
            True if the operation was recorded (budget not exhausted).
        """
        if self.spent_epsilon + epsilon > self.total_epsilon:
            logger.warning(
                "privacy_budget_exceeded",
                requested_epsilon=epsilon,
                remaining=self.remaining_epsilon,
            )
            return False

        self.ledger.append(
            PrivacyBudgetEntry(
                operation=operation,
                epsilon=epsilon,
                delta=delta,
                mechanism=mechanism,
            )
        )

        logger.info(
            "privacy_budget_updated",
            operation=operation,
            spent=self.spent_epsilon,
            remaining=self.remaining_epsilon,
        )
        return True

    def status(self) -> dict[str, Any]:
        """Get current budget status.

        Returns:
            Dict with budget status details.
        """
        return {
            "total_epsilon": self.total_epsilon,
            "total_delta": self.total_delta,
            "spent_epsilon": round(self.spent_epsilon, 6),
            "spent_delta": round(self.spent_delta, 10),
            "remaining_epsilon": round(self.remaining_epsilon, 6),
            "remaining_delta": round(self.remaining_delta, 10),
            "is_exhausted": self.is_exhausted,
            "num_operations": len(self.ledger),
            "advanced_composition_epsilon": round(self.advanced_composition_epsilon(), 6),
            "ledger": [e.to_dict() for e in self.ledger],
        }
