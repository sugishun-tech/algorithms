"""Monte Carlo estimators, precision control, variance reduction, and first passage."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from scipy import stats

from .._utils import get_rng
from ..exceptions import ValidationError
from ..results import MonteCarloResult

Sampler = Callable[[np.random.Generator, int], ArrayLike]


def monte_carlo_estimate(
    sampler: Sampler,
    samples: int,
    *,
    confidence: float = 0.95,
    seed: int | np.random.Generator | None = None,
    metadata: dict[str, Any] | None = None,
) -> MonteCarloResult:
    """Estimate an expectation from independent scalar replications."""

    if samples < 2:
        raise ValidationError("samples must be at least two")
    if not 0 < confidence < 1:
        raise ValidationError("confidence must lie in (0, 1)")
    rng = get_rng(seed)
    values = np.asarray(sampler(rng, samples), dtype=float).reshape(-1)
    if values.size != samples or not np.all(np.isfinite(values)):
        raise ValidationError("sampler must return one finite scalar per replication")
    estimate = float(values.mean())
    variance = float(values.var(ddof=1))
    standard_error = float(np.sqrt(variance / samples))
    quantile = float(stats.t.ppf((1 + confidence) / 2, df=samples - 1))
    half_width = quantile * standard_error
    return MonteCarloResult(
        estimate,
        standard_error,
        (estimate - half_width, estimate + half_width),
        variance,
        samples,
        confidence,
        metadata or {},
    )


def estimate_probability(
    event_sampler: Callable[[np.random.Generator, int], ArrayLike],
    samples: int,
    *,
    confidence: float = 0.95,
    seed: int | np.random.Generator | None = None,
) -> MonteCarloResult:
    """Estimate an event probability from Boolean or 0/1 replications."""

    def sampler(rng: np.random.Generator, n: int) -> NDArray[np.float64]:
        events = np.asarray(event_sampler(rng, n))
        if events.size != n:
            raise ValidationError("event_sampler returned the wrong number of replications")
        return events.astype(float).reshape(-1)

    return monte_carlo_estimate(sampler, samples, confidence=confidence, seed=seed, metadata={"kind": "probability"})


def simulate_until_precision(
    sampler: Sampler,
    *,
    target_half_width: float,
    confidence: float = 0.95,
    batch_size: int = 1_000,
    min_samples: int = 2_000,
    max_samples: int = 1_000_000,
    seed: int | np.random.Generator | None = None,
) -> MonteCarloResult:
    """Accumulate batches until the confidence-interval half-width is small enough."""

    if target_half_width <= 0 or batch_size < 2 or min_samples < 2 or max_samples < min_samples:
        raise ValidationError("invalid precision or sample-count settings")
    rng = get_rng(seed)
    chunks: list[NDArray[np.float64]] = []
    total = 0
    result: MonteCarloResult | None = None
    while total < max_samples:
        count = min(batch_size, max_samples - total)
        values = np.asarray(sampler(rng, count), dtype=float).reshape(-1)
        if values.size != count or not np.all(np.isfinite(values)):
            raise ValidationError("sampler must return one finite scalar per replication")
        chunks.append(values)
        total += count
        if total < min_samples:
            continue
        combined = np.concatenate(chunks)
        estimate = float(combined.mean())
        variance = float(combined.var(ddof=1))
        standard_error = float(np.sqrt(variance / total))
        quantile = float(stats.t.ppf((1 + confidence) / 2, df=total - 1))
        half_width = quantile * standard_error
        result = MonteCarloResult(
            estimate,
            standard_error,
            (estimate - half_width, estimate + half_width),
            variance,
            total,
            confidence,
            {"target_half_width": target_half_width, "reached_target": half_width <= target_half_width},
        )
        if half_width <= target_half_width:
            break
    assert result is not None
    return result


def antithetic_uniform_estimate(
    integrand: Callable[[NDArray[np.float64]], ArrayLike],
    pairs: int,
    *,
    confidence: float = 0.95,
    seed: int | np.random.Generator | None = None,
) -> MonteCarloResult:
    """Estimate ``E[f(U)]`` using paired uniforms ``U`` and ``1-U``."""

    if pairs < 2:
        raise ValidationError("pairs must be at least two")

    def sampler(rng: np.random.Generator, n: int) -> NDArray[np.float64]:
        u = rng.random(n)
        first = np.asarray(integrand(u), dtype=float)
        second = np.asarray(integrand(1.0 - u), dtype=float)
        if first.shape != u.shape or second.shape != u.shape:
            raise ValidationError("integrand must preserve input shape")
        return (first + second) / 2

    return monte_carlo_estimate(sampler, pairs, confidence=confidence, seed=seed, metadata={"variance_reduction": "antithetic"})


def control_variate_estimate(
    target: ArrayLike,
    control: ArrayLike,
    known_control_mean: float,
    *,
    confidence: float = 0.95,
) -> MonteCarloResult:
    """Apply the optimal linear control-variate coefficient to paired samples."""

    y = np.asarray(target, dtype=float).reshape(-1)
    x = np.asarray(control, dtype=float).reshape(-1)
    if y.size != x.size or y.size < 2 or not np.all(np.isfinite(y)) or not np.all(np.isfinite(x)):
        raise ValidationError("target and control must be equally sized finite samples")
    variance_x = float(np.var(x, ddof=1))
    if variance_x <= 0:
        raise ValidationError("control sample must have positive variance")
    coefficient = float(np.cov(y, x, ddof=1)[0, 1] / variance_x)
    adjusted = y - coefficient * (x - float(known_control_mean))
    estimate = float(adjusted.mean())
    variance = float(adjusted.var(ddof=1))
    standard_error = float(np.sqrt(variance / adjusted.size))
    quantile = float(stats.t.ppf((1 + confidence) / 2, adjusted.size - 1))
    half = quantile * standard_error
    return MonteCarloResult(
        estimate,
        standard_error,
        (estimate - half, estimate + half),
        variance,
        adjusted.size,
        confidence,
        {"variance_reduction": "control_variate", "coefficient": coefficient},
    )


def common_random_numbers_difference(
    model_a: Callable[[NDArray[np.float64]], ArrayLike],
    model_b: Callable[[NDArray[np.float64]], ArrayLike],
    samples: int,
    *,
    confidence: float = 0.95,
    seed: int | np.random.Generator | None = None,
) -> MonteCarloResult:
    """Estimate ``E[model_b(U) - model_a(U)]`` using common uniforms."""

    def sampler(rng: np.random.Generator, n: int) -> NDArray[np.float64]:
        uniforms = rng.random(n)
        a = np.asarray(model_a(uniforms), dtype=float)
        b = np.asarray(model_b(uniforms), dtype=float)
        if a.shape != uniforms.shape or b.shape != uniforms.shape:
            raise ValidationError("models must preserve the uniform sample shape")
        return b - a

    return monte_carlo_estimate(sampler, samples, confidence=confidence, seed=seed, metadata={"coupling": "common_random_numbers"})


def first_passage_time(
    step: Callable[[Any, np.random.Generator], Any],
    initial_state: Any,
    stop: Callable[[Any], bool],
    *,
    max_steps: int = 1_000_000,
    seed: int | np.random.Generator | None = None,
) -> tuple[int, Any]:
    """Simulate a Markov-style process until a stopping condition is reached."""

    if max_steps < 1:
        raise ValidationError("max_steps must be positive")
    rng = get_rng(seed)
    state = initial_state
    if stop(state):
        return 0, state
    for time in range(1, max_steps + 1):
        state = step(state, rng)
        if stop(state):
            return time, state
    return max_steps, state


def first_passage_replications(
    step: Callable[[Any, np.random.Generator], Any],
    initial_state: Any,
    stop: Callable[[Any], bool],
    *,
    replications: int,
    max_steps: int = 1_000_000,
    seed: int | np.random.Generator | None = None,
) -> pd.Series:
    """Run independent first-passage replications with one explicit RNG."""

    if replications < 1:
        raise ValidationError("replications must be positive")
    rng = get_rng(seed)
    values = [first_passage_time(step, initial_state, stop, max_steps=max_steps, seed=rng)[0] for _ in range(replications)]
    return pd.Series(values, name="first_passage_time")
