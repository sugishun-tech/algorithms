"""Local sensitivity, parameter sweeps, robustness envelopes, and regret."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from itertools import product
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from ._utils import call_with_parameters
from .exceptions import ValidationError


@dataclass(slots=True, frozen=True)
class SensitivityResult:
    """Local derivative and elasticity for a selected model parameter."""

    parameter: str
    parameter_value: float
    output_value: NDArray[np.float64]
    derivative: NDArray[np.float64]
    elasticity: NDArray[np.float64]
    absolute_step: float
    method: str = "central_difference"

    def to_frame(self, output_names: Sequence[str] | None = None) -> pd.DataFrame:
        size = self.output_value.size
        names = list(output_names) if output_names is not None else [f"y{index}" for index in range(size)]
        if len(names) != size:
            raise ValidationError("output_names has the wrong length")
        return pd.DataFrame(
            {
                "output": self.output_value,
                "derivative": self.derivative,
                "elasticity": self.elasticity,
            },
            index=names,
        )


def finite_difference_derivative(
    function: Callable[[float], ArrayLike | float],
    point: float,
    *,
    relative_step: float | None = None,
) -> NDArray[np.float64]:
    """Compute a scale-aware central-difference derivative."""

    point = float(point)
    if not np.isfinite(point):
        raise ValidationError("point must be finite")
    rel = np.finfo(float).eps ** (1 / 3) if relative_step is None else float(relative_step)
    if rel <= 0:
        raise ValidationError("relative_step must be positive")
    step = rel * max(1.0, abs(point))
    plus = np.atleast_1d(np.asarray(function(point + step), dtype=float))
    minus = np.atleast_1d(np.asarray(function(point - step), dtype=float))
    if plus.shape != minus.shape:
        raise ValidationError("function output shape changed during differentiation")
    return (plus - minus) / (2.0 * step)


def local_sensitivity(
    function: Callable[..., ArrayLike | float],
    parameters: Mapping[str, float],
    parameter: str,
    *,
    relative_step: float = 1e-5,
) -> SensitivityResult:
    """Estimate derivative and dimensionless elasticity for one parameter.

    ``function`` is called with keyword arguments copied from ``parameters``.
    """

    if parameter not in parameters:
        raise ValidationError(f"unknown parameter: {parameter}")
    baseline = {str(key): float(value) for key, value in parameters.items()}
    p0 = baseline[parameter]
    if relative_step <= 0:
        raise ValidationError("relative_step must be positive")
    step = relative_step * max(1.0, abs(p0))
    plus_parameters = baseline.copy()
    minus_parameters = baseline.copy()
    plus_parameters[parameter] = p0 + step
    minus_parameters[parameter] = p0 - step

    y0 = np.atleast_1d(np.asarray(call_with_parameters(function, baseline), dtype=float))
    y_plus = np.atleast_1d(np.asarray(call_with_parameters(function, plus_parameters), dtype=float))
    y_minus = np.atleast_1d(np.asarray(call_with_parameters(function, minus_parameters), dtype=float))
    if y0.shape != y_plus.shape or y0.shape != y_minus.shape:
        raise ValidationError("function output shape changed during sensitivity analysis")

    derivative = (y_plus - y_minus) / (2.0 * step)
    elasticity = np.full_like(derivative, np.nan)
    nonzero = np.abs(y0) > np.finfo(float).tiny
    elasticity[nonzero] = derivative[nonzero] * p0 / y0[nonzero]
    return SensitivityResult(
        parameter=parameter,
        parameter_value=p0,
        output_value=y0,
        derivative=derivative,
        elasticity=elasticity,
        absolute_step=step,
    )


def sensitivity_matrix(
    function: Callable[..., ArrayLike | float],
    parameters: Mapping[str, float],
    *,
    parameter_names: Sequence[str] | None = None,
    relative_step: float = 1e-5,
) -> pd.DataFrame:
    """Compute elasticities of every output to every selected parameter."""

    selected = list(parameter_names) if parameter_names is not None else list(parameters)
    results = [local_sensitivity(function, parameters, name, relative_step=relative_step) for name in selected]
    output_size = results[0].output_value.size if results else 0
    matrix = np.column_stack([result.elasticity for result in results]) if results else np.empty((0, 0))
    return pd.DataFrame(matrix, index=[f"y{index}" for index in range(output_size)], columns=selected)


def parameter_sweep(
    function: Callable[..., ArrayLike | float],
    grid: Mapping[str, Sequence[float]],
    *,
    fixed: Mapping[str, float] | None = None,
    output_names: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Evaluate a model over the Cartesian product of a parameter grid."""

    if not grid:
        raise ValidationError("grid must contain at least one parameter")
    names = list(grid)
    value_lists = [list(map(float, grid[name])) for name in names]
    if any(not values for values in value_lists):
        raise ValidationError("every parameter grid must be nonempty")
    fixed_values = {str(key): float(value) for key, value in (fixed or {}).items()}

    rows: list[dict[str, Any]] = []
    inferred_output_names: list[str] | None = list(output_names) if output_names is not None else None
    for combination in product(*value_lists):
        parameters = fixed_values | dict(zip(names, combination, strict=True))
        output = np.atleast_1d(np.asarray(call_with_parameters(function, parameters), dtype=float))
        if inferred_output_names is None:
            inferred_output_names = [f"y{index}" for index in range(output.size)]
        if len(inferred_output_names) != output.size:
            raise ValidationError("output_names does not match model output size")
        row: dict[str, Any] = parameters.copy()
        row.update(zip(inferred_output_names, output, strict=True))
        rows.append(row)
    return pd.DataFrame(rows)


def robustness_envelope(
    outputs: ArrayLike,
    *,
    quantiles: tuple[float, float] = (0.05, 0.95),
    axis: int = 0,
    output_names: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Summarize scenario outputs with min, quantiles, median, and max."""

    values = np.asarray(outputs, dtype=float)
    if values.size == 0 or not np.all(np.isfinite(values)):
        raise ValidationError("outputs must be nonempty and finite")
    if values.ndim == 0:
        values = values.reshape(1, 1)
        axis = 0
    elif values.ndim == 1:
        if axis not in (0, -1):
            raise ValidationError("axis is invalid for one-dimensional outputs")
        values = values.reshape(-1, 1)
        axis = 0
    elif not -values.ndim <= axis < values.ndim:
        raise ValidationError("axis is out of bounds")
    lower, upper = quantiles
    if not 0 <= lower <= upper <= 1:
        raise ValidationError("quantiles must satisfy 0 <= lower <= upper <= 1")
    summary = {
        "minimum": np.min(values, axis=axis),
        f"q{lower:g}": np.quantile(values, lower, axis=axis),
        "median": np.median(values, axis=axis),
        f"q{upper:g}": np.quantile(values, upper, axis=axis),
        "maximum": np.max(values, axis=axis),
        "mean": np.mean(values, axis=axis),
        "std": (
            np.std(values, axis=axis, ddof=1)
            if values.shape[axis] > 1
            else np.zeros_like(np.mean(values, axis=axis), dtype=float)
        ),
    }
    frame = pd.DataFrame(summary)
    if output_names is not None:
        names = list(output_names)
        if len(names) != len(frame):
            raise ValidationError("output_names has the wrong length")
        frame.index = names
    return frame


def decision_regret(
    objective: Callable[[ArrayLike, Mapping[str, float]], float],
    chosen: ArrayLike,
    optimal: ArrayLike,
    parameters: Mapping[str, float],
    *,
    maximize: bool = True,
) -> float:
    """Loss from using ``chosen`` instead of a scenario-specific optimum."""

    chosen_value = float(objective(chosen, parameters))
    optimal_value = float(objective(optimal, parameters))
    return optimal_value - chosen_value if maximize else chosen_value - optimal_value
