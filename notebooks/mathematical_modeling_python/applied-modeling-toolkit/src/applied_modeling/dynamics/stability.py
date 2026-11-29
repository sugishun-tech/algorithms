"""Eigenvalue-based local stability tests and linear system solutions."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.linalg import expm

from ..exceptions import ValidationError
from ..results import StabilityResult


def continuous_stability(jacobian: ArrayLike, *, tolerance: float = 1e-10) -> StabilityResult:
    """Classify a continuous-time equilibrium from Jacobian eigenvalues."""

    matrix = _square_matrix(jacobian)
    eigenvalues = np.asarray(np.linalg.eigvals(matrix), dtype=complex)
    spectral_abscissa = float(np.max(eigenvalues.real))
    if spectral_abscissa < -tolerance:
        classification = "asymptotically_stable"
        stable: bool | None = True
        message = "all eigenvalues have negative real parts"
    elif spectral_abscissa > tolerance:
        classification = "unstable"
        stable = False
        message = "at least one eigenvalue has a positive real part"
    else:
        classification = "inconclusive"
        stable = None
        message = "one or more eigenvalues lie on the imaginary axis within tolerance"
    return StabilityResult(classification, stable, eigenvalues, spectral_abscissa, message)


def discrete_stability(jacobian: ArrayLike, *, tolerance: float = 1e-10) -> StabilityResult:
    """Classify a discrete-time fixed point from the spectral radius."""

    matrix = _square_matrix(jacobian)
    eigenvalues = np.asarray(np.linalg.eigvals(matrix), dtype=complex)
    radius = float(np.max(np.abs(eigenvalues)))
    if radius < 1.0 - tolerance:
        classification = "asymptotically_stable"
        stable: bool | None = True
        message = "all eigenvalues lie strictly inside the unit circle"
    elif radius > 1.0 + tolerance:
        classification = "unstable"
        stable = False
        message = "at least one eigenvalue lies outside the unit circle"
    else:
        classification = "inconclusive"
        stable = None
        message = "an eigenvalue lies on the unit circle within tolerance"
    return StabilityResult(classification, stable, eigenvalues, radius, message)


def classify_linear_2d(matrix: ArrayLike, *, discrete: bool = False, tolerance: float = 1e-10) -> str:
    """Return a geometric phase-type label for a two-dimensional linearization."""

    A = _square_matrix(matrix)
    if A.shape != (2, 2):
        raise ValidationError("classify_linear_2d requires a 2x2 matrix")
    eigenvalues = np.linalg.eigvals(A)
    if discrete:
        stability = discrete_stability(A, tolerance=tolerance)
    else:
        stability = continuous_stability(A, tolerance=tolerance)
    if np.any(np.abs(eigenvalues.imag) > tolerance):
        if stability.stable is True:
            return "spiral_sink"
        if stability.stable is False:
            return "spiral_source"
        return "center_or_neutral_spiral"
    real = eigenvalues.real
    if not discrete and real[0] * real[1] < -tolerance:
        return "saddle"
    if discrete and (abs(real[0]) < 1 < abs(real[1]) or abs(real[1]) < 1 < abs(real[0])):
        return "saddle"
    if stability.stable is True:
        return "stable_node"
    if stability.stable is False:
        return "unstable_node"
    return "nonhyperbolic"


def continuous_linear_trajectory(
    matrix: ArrayLike,
    initial: ArrayLike,
    times: ArrayLike,
) -> NDArray[np.float64]:
    """Exact trajectory ``exp(A t) x0`` of a linear continuous system."""

    A = _square_matrix(matrix)
    x0 = np.asarray(initial, dtype=float).reshape(-1)
    if x0.size != A.shape[0]:
        raise ValidationError("initial has the wrong dimension")
    t = np.asarray(times, dtype=float).reshape(-1)
    return np.vstack([expm(A * value) @ x0 for value in t])


def discrete_linear_trajectory(matrix: ArrayLike, initial: ArrayLike, steps: int) -> NDArray[np.float64]:
    """Exact iteration of ``x[n+1] = A x[n]``."""

    A = _square_matrix(matrix)
    x0 = np.asarray(initial, dtype=float).reshape(-1)
    if x0.size != A.shape[0] or steps < 0:
        raise ValidationError("invalid initial dimension or step count")
    states = np.empty((steps + 1, x0.size), dtype=float)
    states[0] = x0
    for index in range(steps):
        states[index + 1] = A @ states[index]
    return states


def _square_matrix(value: ArrayLike) -> NDArray[np.float64]:
    matrix = np.asarray(value, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValidationError("matrix must be square")
    if not np.all(np.isfinite(matrix)):
        raise ValidationError("matrix must be finite")
    return matrix
