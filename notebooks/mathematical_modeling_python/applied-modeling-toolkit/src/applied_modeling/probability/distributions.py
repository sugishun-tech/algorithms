"""Reusable discrete and continuous probability-model primitives."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import integrate

from .._utils import as_1d, get_rng
from ..exceptions import ValidationError


@dataclass(slots=True, frozen=True)
class DiscreteDistribution:
    """Finite discrete distribution with exact moments and sampling."""

    values: NDArray[np.float64]
    probabilities: NDArray[np.float64]

    def __init__(self, values: ArrayLike, probabilities: ArrayLike, *, normalize: bool = False) -> None:
        value_array = as_1d(values, name="values")
        probability_array = as_1d(probabilities, name="probabilities")
        if value_array.size != probability_array.size:
            raise ValidationError("values and probabilities must have equal length")
        if np.any(probability_array < 0):
            raise ValidationError("probabilities must be nonnegative")
        total = float(probability_array.sum())
        if normalize:
            if total <= 0:
                raise ValidationError("probabilities must have positive total mass")
            probability_array = probability_array / total
        elif not np.isclose(total, 1.0, atol=1e-10):
            raise ValidationError(f"probabilities must sum to one; got {total}")
        object.__setattr__(self, "values", value_array.copy())
        object.__setattr__(self, "probabilities", probability_array.copy())

    @property
    def mean(self) -> float:
        return float(np.dot(self.values, self.probabilities))

    @property
    def variance(self) -> float:
        centered = self.values - self.mean
        return float(np.dot(centered * centered, self.probabilities))

    @property
    def standard_deviation(self) -> float:
        return float(np.sqrt(self.variance))

    def expectation(self, function: Callable[[NDArray[np.float64]], ArrayLike]) -> float:
        transformed = np.asarray(function(self.values), dtype=float)
        if transformed.shape != self.values.shape:
            raise ValidationError("function must preserve the value array shape")
        return float(np.dot(transformed, self.probabilities))

    def cdf(self, point: float) -> float:
        return float(self.probabilities[self.values <= point].sum())

    def sample(self, size: int = 1, *, seed: int | np.random.Generator | None = None) -> NDArray[np.float64]:
        if size < 0:
            raise ValidationError("size must be nonnegative")
        rng = get_rng(seed)
        return rng.choice(self.values, size=size, p=self.probabilities)

    def convolve(self, other: "DiscreteDistribution", *, decimals: int = 12) -> "DiscreteDistribution":
        sums = (self.values[:, None] + other.values[None, :]).ravel()
        probabilities = (self.probabilities[:, None] * other.probabilities[None, :]).ravel()
        rounded = np.round(sums, decimals=decimals)
        unique, inverse = np.unique(rounded, return_inverse=True)
        combined = np.zeros(unique.size, dtype=float)
        np.add.at(combined, inverse, probabilities)
        return DiscreteDistribution(unique, combined, normalize=True)


def conditional_probability(joint: float, conditioning: float) -> float:
    """Return ``P(A and B) / P(B)`` with validation."""

    joint = float(joint)
    conditioning = float(conditioning)
    if not 0 <= joint <= conditioning <= 1:
        raise ValidationError("probabilities must satisfy 0 <= joint <= conditioning <= 1")
    if conditioning == 0:
        raise ValidationError("conditioning event must have positive probability")
    return joint / conditioning


def bayes_update(prior: ArrayLike, likelihood: ArrayLike) -> NDArray[np.float64]:
    """Update a finite hypothesis distribution from likelihood values."""

    prior_array = as_1d(prior, name="prior")
    likelihood_array = as_1d(likelihood, name="likelihood")
    if prior_array.size != likelihood_array.size:
        raise ValidationError("prior and likelihood must have equal length")
    if np.any(prior_array < 0) or np.any(likelihood_array < 0):
        raise ValidationError("prior and likelihood must be nonnegative")
    evidence = float(np.dot(prior_array, likelihood_array))
    if evidence <= 0:
        raise ValidationError("evidence probability must be positive")
    posterior = prior_array * likelihood_array / evidence
    return posterior


def moment_from_density(
    density: Callable[[float], float],
    order: int,
    support: tuple[float, float] = (-np.inf, np.inf),
    *,
    center: float = 0.0,
    **quad_options,
) -> float:
    """Numerically integrate a raw or centered moment of a density."""

    if order < 0:
        raise ValidationError("order must be nonnegative")
    lower, upper = support
    value, _ = integrate.quad(
        lambda x: ((x - center) ** order) * float(density(x)),
        lower,
        upper,
        **quad_options,
    )
    return float(value)


def inverse_transform_sample(
    quantile: Callable[[NDArray[np.float64]], ArrayLike],
    size: int,
    *,
    seed: int | np.random.Generator | None = None,
) -> NDArray[np.float64]:
    """Generate samples by applying a quantile function to uniform values."""

    if size < 0:
        raise ValidationError("size must be nonnegative")
    rng = get_rng(seed)
    uniforms = rng.random(size)
    samples = np.asarray(quantile(uniforms), dtype=float)
    if samples.shape != uniforms.shape:
        raise ValidationError("quantile function must preserve input shape")
    return samples


def exponential_waiting_times(
    rate: float,
    size: int,
    *,
    seed: int | np.random.Generator | None = None,
) -> NDArray[np.float64]:
    """Generate exponential waiting times using inverse transformation."""

    rate = float(rate)
    if rate <= 0:
        raise ValidationError("rate must be positive")
    return inverse_transform_sample(lambda u: -np.log1p(-u) / rate, size, seed=seed)


def poisson_arrival_times(
    rate: float,
    horizon: float,
    *,
    seed: int | np.random.Generator | None = None,
) -> NDArray[np.float64]:
    """Simulate a homogeneous Poisson process up to ``horizon``."""

    rate = float(rate)
    horizon = float(horizon)
    if rate <= 0 or horizon < 0:
        raise ValidationError("rate must be positive and horizon nonnegative")
    rng = get_rng(seed)
    arrivals: list[float] = []
    time = 0.0
    while True:
        time += float(rng.exponential(1.0 / rate))
        if time > horizon:
            break
        arrivals.append(time)
    return np.asarray(arrivals, dtype=float)
