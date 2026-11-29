"""Transparent Newton solvers for scalar equations and nonlinear systems."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike

from .._utils import as_1d, numerical_jacobian
from ..exceptions import ConvergenceError, ValidationError
from ..results import ConvergenceInfo, RootResult


def newton_scalar(
    function: Callable[[float], float],
    derivative: Callable[[float], float],
    initial: float,
    *,
    max_iterations: int = 50,
    absolute_tolerance: float = 1e-10,
    relative_tolerance: float = 1e-10,
    derivative_tolerance: float = 1e-14,
    damping: float = 1.0,
    raise_on_failure: bool = False,
) -> RootResult:
    """Solve ``function(x) = 0`` by Newton's method.

    The full iterate history is returned so convergence can be inspected and
    independently verified.
    """

    if max_iterations < 1:
        raise ValidationError("max_iterations must be positive")
    if not 0 < damping <= 1:
        raise ValidationError("damping must lie in (0, 1]")

    x = float(initial)
    history = [x]
    converged = False
    message = "maximum iterations reached"

    for iteration in range(1, max_iterations + 1):
        fx = float(function(x))
        if not np.isfinite(fx):
            message = "function returned a non-finite value"
            break
        if abs(fx) <= absolute_tolerance:
            converged = True
            message = "residual tolerance satisfied"
            break
        dfx = float(derivative(x))
        if not np.isfinite(dfx) or abs(dfx) <= derivative_tolerance:
            message = "derivative is zero or non-finite"
            break
        step = damping * fx / dfx
        candidate = x - step
        history.append(candidate)
        if abs(candidate - x) <= absolute_tolerance + relative_tolerance * abs(candidate):
            x = candidate
            converged = abs(float(function(x))) <= max(absolute_tolerance, 10 * np.finfo(float).eps)
            message = "step tolerance satisfied" if converged else "step stagnated before residual converged"
            break
        x = candidate
    else:
        iteration = max_iterations

    residual = float(function(x))
    info = ConvergenceInfo(converged, iteration, abs(residual), message)
    result = RootResult(x, residual, info, np.asarray(history, dtype=float))
    if raise_on_failure and not converged:
        raise ConvergenceError(message)
    return result


def newton_system(
    function: Callable[[np.ndarray], ArrayLike],
    initial: ArrayLike,
    *,
    jacobian: Callable[[np.ndarray], ArrayLike] | None = None,
    max_iterations: int = 50,
    absolute_tolerance: float = 1e-10,
    relative_tolerance: float = 1e-10,
    damping: float = 1.0,
    backtracking: bool = True,
    raise_on_failure: bool = False,
) -> RootResult:
    """Solve a square nonlinear system with Newton steps.

    A numerical Jacobian is used when ``jacobian`` is omitted. Linear systems
    are solved directly; the inverse matrix is never formed.
    """

    if max_iterations < 1:
        raise ValidationError("max_iterations must be positive")
    if not 0 < damping <= 1:
        raise ValidationError("damping must lie in (0, 1]")

    x = as_1d(initial, name="initial").copy()
    history = [x.copy()]
    converged = False
    message = "maximum iterations reached"

    for iteration in range(1, max_iterations + 1):
        residual = np.asarray(function(x), dtype=float).reshape(-1)
        if residual.size != x.size:
            raise ValidationError("Newton's method requires a square system")
        residual_norm = float(np.linalg.norm(residual, ord=np.inf))
        if not np.isfinite(residual_norm):
            message = "function returned non-finite values"
            break
        if residual_norm <= absolute_tolerance:
            converged = True
            message = "residual tolerance satisfied"
            break

        matrix = (
            np.asarray(jacobian(x), dtype=float)
            if jacobian is not None
            else numerical_jacobian(function, x)
        )
        if matrix.shape != (x.size, x.size):
            raise ValidationError(f"Jacobian must have shape {(x.size, x.size)}")
        try:
            direction = np.linalg.solve(matrix, residual)
        except np.linalg.LinAlgError:
            message = "Jacobian is singular"
            break

        scale = damping
        candidate = x - scale * direction
        if backtracking:
            current_norm = residual_norm
            while scale > 2.0**-20:
                candidate_residual = np.asarray(function(candidate), dtype=float).reshape(-1)
                if np.all(np.isfinite(candidate_residual)) and np.linalg.norm(candidate_residual, ord=np.inf) < current_norm:
                    break
                scale *= 0.5
                candidate = x - scale * direction

        step_norm = float(np.linalg.norm(candidate - x, ord=np.inf))
        history.append(candidate.copy())
        x = candidate
        if step_norm <= absolute_tolerance + relative_tolerance * max(1.0, float(np.linalg.norm(x, ord=np.inf))):
            final_residual = np.asarray(function(x), dtype=float).reshape(-1)
            converged = float(np.linalg.norm(final_residual, ord=np.inf)) <= absolute_tolerance
            message = "step tolerance satisfied" if converged else "step stagnated before residual converged"
            break
    else:
        iteration = max_iterations

    residual = np.asarray(function(x), dtype=float).reshape(-1)
    info = ConvergenceInfo(
        converged,
        iteration,
        float(np.linalg.norm(residual, ord=np.inf)),
        message,
    )
    result = RootResult(x, residual, info, np.vstack(history))
    if raise_on_failure and not converged:
        raise ConvergenceError(message)
    return result
