"""Data preparation for vector fields, nullclines, and phase portraits."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..exceptions import ValidationError


@dataclass(slots=True, frozen=True)
class VectorFieldGrid:
    """Regular grid of coordinates and two vector-field components."""

    x: NDArray[np.float64]
    y: NDArray[np.float64]
    u: NDArray[np.float64]
    v: NDArray[np.float64]


def vector_field_grid(
    field: Callable[[NDArray[np.float64]], ArrayLike],
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    *,
    density: int = 21,
    normalize: bool = False,
) -> VectorFieldGrid:
    """Evaluate a two-dimensional autonomous vector field on a regular grid."""

    if density < 2:
        raise ValidationError("density must be at least 2")
    x_values = np.linspace(*map(float, x_range), density)
    y_values = np.linspace(*map(float, y_range), density)
    x_grid, y_grid = np.meshgrid(x_values, y_values)
    vectors = np.asarray(
        [field(np.asarray([x, y], dtype=float)) for x, y in zip(x_grid.ravel(), y_grid.ravel(), strict=True)],
        dtype=float,
    )
    if vectors.shape != (density * density, 2):
        raise ValidationError("field must return a two-dimensional vector")
    u = vectors[:, 0].reshape(x_grid.shape)
    v = vectors[:, 1].reshape(y_grid.shape)
    if normalize:
        norm = np.hypot(u, v)
        nonzero = norm > 0
        u = np.divide(u, norm, out=np.zeros_like(u), where=nonzero)
        v = np.divide(v, norm, out=np.zeros_like(v), where=nonzero)
    return VectorFieldGrid(x_grid, y_grid, u, v)


def nullcline_values(
    field: Callable[[NDArray[np.float64]], ArrayLike],
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    *,
    density: int = 201,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Return component grids whose zero contours are the two nullclines."""

    grid = vector_field_grid(field, x_range, y_range, density=density, normalize=False)
    return grid.x, grid.y, grid.u, grid.v
