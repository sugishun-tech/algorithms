"""Multivariable search, local optimization, and stationary-point analysis."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import optimize as scipy_optimize

from .._utils import as_1d, get_rng
from ..exceptions import ValidationError
from ..results import OptimizationResult


@dataclass(slots=True, frozen=True)
class StationaryPointClassification:
    """Hessian-eigenvalue classification of a stationary point."""

    classification: str
    eigenvalues: NDArray[np.float64]


def random_search(
    objective: Callable[[NDArray[np.float64]], float],
    bounds: Sequence[tuple[float, float]],
    *,
    samples: int = 10_000,
    maximize: bool = False,
    seed: int | np.random.Generator | None = None,
) -> OptimizationResult:
    """Global random search over a rectangular feasible region."""

    if samples < 1:
        raise ValidationError("samples must be positive")
    lower = np.asarray([item[0] for item in bounds], dtype=float)
    upper = np.asarray([item[1] for item in bounds], dtype=float)
    if lower.size == 0 or np.any(lower >= upper):
        raise ValidationError("every bound must satisfy lower < upper")
    rng = get_rng(seed)
    points = rng.uniform(lower, upper, size=(samples, lower.size))
    values = np.asarray([float(objective(point)) for point in points])
    if not np.all(np.isfinite(values)):
        raise ValidationError("objective returned non-finite values")
    index = int(np.argmax(values) if maximize else np.argmin(values))
    return OptimizationResult(
        x=points[index].copy(),
        objective=float(values[index]),
        success=True,
        message=f"best of {samples} random feasible points",
        evaluations=samples,
    )


def optimize(
    objective: Callable[[NDArray[np.float64]], float],
    initial: ArrayLike,
    *,
    maximize: bool = False,
    method: str | None = None,
    jacobian: Callable[[NDArray[np.float64]], ArrayLike] | None = None,
    hessian: Callable[[NDArray[np.float64]], ArrayLike] | None = None,
    bounds: Sequence[tuple[float | None, float | None]] | scipy_optimize.Bounds | None = None,
    constraints=(),
    tolerance: float | None = None,
    options: dict | None = None,
) -> OptimizationResult:
    """Uniform wrapper around :func:`scipy.optimize.minimize`."""

    x0 = as_1d(initial, name="initial")
    sign = -1.0 if maximize else 1.0

    def transformed(x: NDArray[np.float64]) -> float:
        return sign * float(objective(x))

    transformed_jac = None
    if jacobian is not None:
        transformed_jac = lambda x: sign * np.asarray(jacobian(x), dtype=float)
    transformed_hess = None
    if hessian is not None:
        transformed_hess = lambda x: sign * np.asarray(hessian(x), dtype=float)

    result = optimize_module_minimize(
        transformed,
        x0,
        method=method,
        jac=transformed_jac,
        hess=transformed_hess,
        bounds=bounds,
        constraints=constraints,
        tol=tolerance,
        options=options,
    )
    return OptimizationResult(
        x=np.asarray(result.x, dtype=float),
        objective=float(objective(np.asarray(result.x, dtype=float))),
        success=bool(result.success),
        message=str(result.message),
        iterations=int(getattr(result, "nit", 0)),
        evaluations=int(getattr(result, "nfev", 0)),
        raw=result,
    )


def optimize_module_minimize(*args, **kwargs):
    """Indirection that keeps the public function name pleasantly short."""

    return scipy_optimize.minimize(*args, **kwargs)


def global_then_local(
    objective: Callable[[NDArray[np.float64]], float],
    bounds: Sequence[tuple[float, float]],
    *,
    maximize: bool = False,
    global_samples: int = 5_000,
    seed: int | np.random.Generator | None = None,
    method: str = "L-BFGS-B",
    jacobian: Callable[[NDArray[np.float64]], ArrayLike] | None = None,
    options: dict | None = None,
) -> OptimizationResult:
    """Use random search to seed a bounded local optimizer."""

    coarse = random_search(objective, bounds, samples=global_samples, maximize=maximize, seed=seed)
    refined = optimize(
        objective,
        coarse.x,
        maximize=maximize,
        method=method,
        jacobian=jacobian,
        bounds=bounds,
        options=options,
    )
    if not refined.success:
        return coarse
    return refined


def classify_stationary_point(hessian_matrix: ArrayLike, *, tolerance: float = 1e-10) -> StationaryPointClassification:
    """Classify a stationary point from Hessian eigenvalues."""

    matrix = np.asarray(hessian_matrix, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValidationError("hessian_matrix must be square")
    eigenvalues = np.linalg.eigvalsh((matrix + matrix.T) / 2.0)
    if np.all(eigenvalues > tolerance):
        label = "strict_local_minimum"
    elif np.all(eigenvalues < -tolerance):
        label = "strict_local_maximum"
    elif np.any(eigenvalues > tolerance) and np.any(eigenvalues < -tolerance):
        label = "saddle"
    else:
        label = "inconclusive"
    return StationaryPointClassification(label, eigenvalues)
