"""Iterated maps, bifurcations, Lyapunov exponents, and box counting."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from .._utils import as_1d
from ..exceptions import ValidationError


@dataclass(slots=True, frozen=True)
class BoxCountingResult:
    """Estimated box-counting dimension and its log-log regression data."""

    dimension: float
    scales: NDArray[np.float64]
    occupied_boxes: NDArray[np.int64]
    r_squared: float


def iterate_map(
    mapping: Callable[[float], float],
    initial: float,
    *,
    steps: int,
    burn_in: int = 0,
) -> NDArray[np.float64]:
    """Iterate a scalar map after discarding a transient."""

    if steps < 0 or burn_in < 0:
        raise ValidationError("steps and burn_in must be nonnegative")
    value = float(initial)
    for _ in range(burn_in):
        value = float(mapping(value))
    output = np.empty(steps, dtype=float)
    for index in range(steps):
        value = float(mapping(value))
        output[index] = value
    return output


def lyapunov_exponent_map(
    mapping: Callable[[float], float],
    derivative: Callable[[float], float],
    initial: float,
    *,
    steps: int = 10_000,
    burn_in: int = 1_000,
    floor: float = 1e-300,
) -> float:
    """Estimate the largest Lyapunov exponent of a one-dimensional map."""

    value = float(initial)
    for _ in range(burn_in):
        value = float(mapping(value))
    total = 0.0
    for _ in range(steps):
        slope = abs(float(derivative(value)))
        total += np.log(max(slope, floor))
        value = float(mapping(value))
    return total / steps


def bifurcation_data(
    map_factory: Callable[[float], Callable[[float], float]],
    parameters: Sequence[float],
    *,
    initial: float = 0.5,
    burn_in: int = 1_000,
    keep: int = 100,
) -> pd.DataFrame:
    """Generate long-run states for a parameterized scalar map."""

    rows: list[tuple[float, float]] = []
    for parameter in parameters:
        values = iterate_map(map_factory(float(parameter)), initial, steps=keep, burn_in=burn_in)
        rows.extend((float(parameter), float(value)) for value in values)
    return pd.DataFrame(rows, columns=["parameter", "state"])


def trajectory_separation(
    mapping: Callable[[NDArray[np.float64]], ArrayLike],
    initial: ArrayLike,
    perturbation: ArrayLike,
    *,
    steps: int,
) -> NDArray[np.float64]:
    """Measure sensitive dependence between two nearby discrete trajectories."""

    first = as_1d(initial, name="initial").copy()
    second = first + as_1d(perturbation, name="perturbation")
    if first.shape != second.shape:
        raise ValidationError("initial and perturbation have incompatible shapes")
    distances = np.empty(steps + 1, dtype=float)
    distances[0] = np.linalg.norm(second - first)
    for index in range(steps):
        first = np.asarray(mapping(first), dtype=float).reshape(-1)
        second = np.asarray(mapping(second), dtype=float).reshape(-1)
        distances[index + 1] = np.linalg.norm(second - first)
    return distances


def box_counting_dimension(
    points: ArrayLike,
    *,
    box_sizes: Sequence[float] | None = None,
) -> BoxCountingResult:
    """Estimate box-counting dimension of a point cloud.

    Points are rescaled independently to the unit hypercube before counting.
    """

    cloud = np.asarray(points, dtype=float)
    if cloud.ndim == 1:
        cloud = cloud[:, None]
    if cloud.ndim != 2 or cloud.shape[0] < 2:
        raise ValidationError("points must be a nontrivial point cloud")
    minimum = cloud.min(axis=0)
    span = cloud.max(axis=0) - minimum
    active = span > 0
    if not np.any(active):
        raise ValidationError("point cloud has zero extent")
    scaled = (cloud[:, active] - minimum[active]) / span[active]
    sizes = np.asarray(box_sizes if box_sizes is not None else 2.0 ** -np.arange(1, 9), dtype=float)
    if np.any((sizes <= 0) | (sizes >= 1)):
        raise ValidationError("box_sizes must lie in (0, 1)")
    counts: list[int] = []
    for size in sizes:
        indices = np.floor(np.minimum(scaled, np.nextafter(1.0, 0.0)) / size).astype(np.int64)
        counts.append(np.unique(indices, axis=0).shape[0])
    counts_array = np.asarray(counts, dtype=np.int64)
    x = np.log(1.0 / sizes)
    y = np.log(counts_array)
    slope, intercept = np.polyfit(x, y, 1)
    fitted = intercept + slope * x
    denominator = np.sum((y - y.mean()) ** 2)
    r_squared = 1.0 - np.sum((y - fitted) ** 2) / denominator if denominator > 0 else 1.0
    return BoxCountingResult(float(slope), sizes, counts_array, float(r_squared))
