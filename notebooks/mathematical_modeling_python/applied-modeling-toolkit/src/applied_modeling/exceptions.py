"""Domain-specific exceptions used throughout :mod:`applied_modeling`."""

from __future__ import annotations


class AppliedModelingError(Exception):
    """Base exception for the package."""


class ValidationError(AppliedModelingError, ValueError):
    """Raised when a mathematical object violates required invariants."""


class ConvergenceError(AppliedModelingError, RuntimeError):
    """Raised when a numerical method fails and ``raise_on_failure`` is enabled."""


class InfeasibleModelError(AppliedModelingError, RuntimeError):
    """Raised when an optimization model is infeasible."""
