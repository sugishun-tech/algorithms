"""Internal numerical helpers."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .exceptions import ValidationError

FloatArray = NDArray[np.float64]


def as_float_array(value: ArrayLike, *, ndim: int | None = None, name: str = "value") -> FloatArray:
    """Convert input to a finite ``float64`` NumPy array.

    Parameters
    ----------
    value:
        Array-like input.
    ndim:
        Required number of dimensions. ``None`` accepts any dimensionality.
    name:
        Name used in validation messages.
    """

    array = np.asarray(value, dtype=float)
    if ndim is not None and array.ndim != ndim:
        raise ValidationError(f"{name} must have ndim={ndim}; got shape {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValidationError(f"{name} must contain only finite values")
    return array


def as_1d(value: ArrayLike, *, name: str = "value", allow_empty: bool = False) -> FloatArray:
    """Convert input to a finite one-dimensional ``float64`` array."""

    array = as_float_array(value, ndim=1, name=name)
    if not allow_empty and array.size == 0:
        raise ValidationError(f"{name} must not be empty")
    return array


def get_rng(seed: int | np.random.Generator | None = None) -> np.random.Generator:
    """Return a NumPy random generator without touching global RNG state."""

    if isinstance(seed, np.random.Generator):
        return seed
    return np.random.default_rng(seed)


def numerical_jacobian(
    function: Callable[[FloatArray], ArrayLike],
    point: ArrayLike,
    *,
    relative_step: float | None = None,
) -> FloatArray:
    """Central-difference Jacobian with scale-aware perturbations."""

    x = as_1d(point, name="point")
    y0 = np.atleast_1d(np.asarray(function(x), dtype=float))
    if not np.all(np.isfinite(y0)):
        raise ValidationError("function(point) returned non-finite values")

    eps = np.finfo(float).eps
    base_step = eps ** (1 / 3) if relative_step is None else float(relative_step)
    if base_step <= 0:
        raise ValidationError("relative_step must be positive")

    jacobian = np.empty((y0.size, x.size), dtype=float)
    for column in range(x.size):
        step = base_step * max(1.0, abs(x[column]))
        plus = x.copy()
        minus = x.copy()
        plus[column] += step
        minus[column] -= step
        f_plus = np.atleast_1d(np.asarray(function(plus), dtype=float))
        f_minus = np.atleast_1d(np.asarray(function(minus), dtype=float))
        if f_plus.shape != y0.shape or f_minus.shape != y0.shape:
            raise ValidationError("function output shape changed during differentiation")
        jacobian[:, column] = (f_plus - f_minus) / (2.0 * step)
    return jacobian


def deduplicate_rows(points: Iterable[ArrayLike], *, atol: float = 1e-8, rtol: float = 1e-6) -> list[FloatArray]:
    """Deduplicate nearby points while preserving their first occurrence."""

    unique: list[FloatArray] = []
    for point in points:
        candidate = as_1d(point, name="point")
        if not any(np.allclose(candidate, current, atol=atol, rtol=rtol) for current in unique):
            unique.append(candidate)
    return unique


def validate_names(names: Sequence[str] | None, size: int, *, prefix: str) -> tuple[str, ...]:
    """Validate unique labels or synthesize deterministic default names."""

    if names is None:
        return tuple(f"{prefix}{index}" for index in range(size))
    if len(names) != size:
        raise ValidationError(f"expected {size} names; got {len(names)}")
    normalized = tuple(str(name) for name in names)
    if len(set(normalized)) != size:
        raise ValidationError("names must be unique")
    return normalized


def call_with_parameters(function: Callable[..., Any], parameters: dict[str, float]) -> Any:
    """Small indirection used by sensitivity tools and examples."""

    return function(**parameters)
