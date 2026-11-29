"""One-variable optimization with global inspection and local refinement."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy import optimize

from ..exceptions import ValidationError
from ..results import OptimizationResult


def optimize_scalar(
    objective: Callable[[float], float],
    *,
    bounds: tuple[float, float] | None = None,
    bracket: tuple[float, float] | tuple[float, float, float] | None = None,
    maximize: bool = False,
    tolerance: float = 1e-10,
    options: dict[str, float | int | bool] | None = None,
) -> OptimizationResult:
    """Minimize or maximize a scalar objective using SciPy.

    Bounded problems use the bounded Brent method. Unbounded problems use
    Brent's method and may accept an optional bracket.
    """

    sign = -1.0 if maximize else 1.0

    def transformed(x: float) -> float:
        value = float(objective(float(x)))
        return sign * value

    if bounds is not None:
        lower, upper = map(float, bounds)
        if not lower < upper:
            raise ValidationError("bounds must satisfy lower < upper")
        result = optimize.minimize_scalar(
            transformed,
            bounds=(lower, upper),
            method="bounded",
            options={"xatol": tolerance, **(options or {})},
        )
    else:
        result = optimize.minimize_scalar(
            transformed,
            bracket=bracket,
            method="brent",
            options={"xtol": tolerance, **(options or {})},
        )
    x = float(result.x)
    return OptimizationResult(
        x=np.asarray([x]),
        objective=float(objective(x)),
        success=bool(result.success),
        message=str(result.message),
        iterations=int(getattr(result, "nit", 0)),
        evaluations=int(getattr(result, "nfev", 0)),
        raw=result,
    )


def global_scalar_optimize(
    objective: Callable[[float], float],
    bounds: tuple[float, float],
    *,
    maximize: bool = False,
    grid_points: int = 501,
    local_tolerance: float = 1e-10,
) -> OptimizationResult:
    """Inspect a full bounded interval, then refine the best grid neighborhood.

    This mirrors the sound numerical habit of using a global method before a
    fast local solver. It remains a heuristic for general multimodal functions.
    """

    lower, upper = map(float, bounds)
    if not lower < upper:
        raise ValidationError("bounds must satisfy lower < upper")
    if grid_points < 3:
        raise ValidationError("grid_points must be at least 3")

    grid = np.linspace(lower, upper, grid_points)
    values = np.asarray([float(objective(x)) for x in grid])
    if not np.all(np.isfinite(values)):
        raise ValidationError("objective returned non-finite values on the global grid")
    best_index = int(np.argmax(values) if maximize else np.argmin(values))
    left_index = max(0, best_index - 1)
    right_index = min(grid_points - 1, best_index + 1)
    local_bounds = (float(grid[left_index]), float(grid[right_index]))
    if local_bounds[0] == local_bounds[1]:
        x = float(grid[best_index])
        return OptimizationResult(np.asarray([x]), float(values[best_index]), True, "grid endpoint optimum")
    return optimize_scalar(
        objective,
        bounds=local_bounds,
        maximize=maximize,
        tolerance=local_tolerance,
    )
