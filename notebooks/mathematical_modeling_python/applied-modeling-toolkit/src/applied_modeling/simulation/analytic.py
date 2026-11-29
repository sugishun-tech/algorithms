"""Exact finite-state probability propagation, an analytic alternative to Monte Carlo."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from .._utils import as_1d, validate_names
from ..exceptions import ValidationError


def propagate_distribution(
    initial_distribution: ArrayLike,
    transition: ArrayLike | Sequence[ArrayLike],
    steps: int,
    *,
    state_names: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Propagate probability mass through homogeneous or time-varying transitions."""

    initial = as_1d(initial_distribution, name="initial_distribution")
    if np.any(initial < 0) or not np.isclose(initial.sum(), 1.0):
        raise ValidationError("initial_distribution must be a probability vector")
    if steps < 0:
        raise ValidationError("steps must be nonnegative")
    names = validate_names(state_names, initial.size, prefix="state")

    if isinstance(transition, (list, tuple)):
        matrices = [np.asarray(matrix, dtype=float) for matrix in transition]
        if len(matrices) < steps:
            raise ValidationError("not enough time-varying transition matrices")
    else:
        matrix = np.asarray(transition, dtype=float)
        matrices = [matrix] * steps
    for matrix in matrices[:steps]:
        if matrix.shape != (initial.size, initial.size) or np.any(matrix < -1e-12) or not np.allclose(matrix.sum(axis=1), 1.0):
            raise ValidationError("each transition matrix must be row-stochastic")

    output = np.empty((steps + 1, initial.size), dtype=float)
    output[0] = initial
    for index in range(steps):
        output[index + 1] = output[index] @ matrices[index]
    frame = pd.DataFrame(output, columns=names)
    frame.index.name = "step"
    return frame


def event_probability_by_absorption(
    initial_distribution: ArrayLike,
    transition_matrix: ArrayLike,
    event_states: Sequence[int],
    horizon: int,
) -> float:
    """Compute event-by-horizon probability after making event states absorbing."""

    matrix = np.asarray(transition_matrix, dtype=float).copy()
    initial = as_1d(initial_distribution, name="initial_distribution")
    if matrix.shape != (initial.size, initial.size):
        raise ValidationError("transition matrix shape does not match initial distribution")
    events = sorted(set(map(int, event_states)))
    if not events or any(index < 0 or index >= initial.size for index in events):
        raise ValidationError("event_states contains invalid states")
    for state in events:
        matrix[state] = 0.0
        matrix[state, state] = 1.0
    final = initial @ np.linalg.matrix_power(matrix, int(horizon))
    return float(final[events].sum())


def finite_horizon_expected_reward(
    initial_distribution: ArrayLike,
    transition_matrix: ArrayLike,
    state_reward: ArrayLike,
    horizon: int,
    *,
    discount: float = 1.0,
) -> float:
    """Expected discounted state reward from times ``0`` through ``horizon``."""

    distribution = as_1d(initial_distribution, name="initial_distribution")
    matrix = np.asarray(transition_matrix, dtype=float)
    reward = as_1d(state_reward, name="state_reward")
    if matrix.shape != (distribution.size, distribution.size) or reward.size != distribution.size:
        raise ValidationError("incompatible model dimensions")
    if not np.isclose(distribution.sum(), 1.0) or np.any(distribution < 0):
        raise ValidationError("initial_distribution must be a probability vector")
    if horizon < 0 or not 0 <= discount <= 1:
        raise ValidationError("invalid horizon or discount")
    total = 0.0
    current = distribution.copy()
    for time in range(horizon + 1):
        total += discount**time * float(current @ reward)
        current = current @ matrix
    return total


def backward_event_probability(
    transition_matrix: ArrayLike,
    terminal_values: ArrayLike,
    horizon: int,
) -> NDArray[np.float64]:
    """Backward dynamic program for finite-horizon terminal events or payoffs."""

    matrix = np.asarray(transition_matrix, dtype=float)
    terminal = as_1d(terminal_values, name="terminal_values")
    if matrix.shape != (terminal.size, terminal.size):
        raise ValidationError("transition matrix shape does not match terminal_values")
    if horizon < 0:
        raise ValidationError("horizon must be nonnegative")
    value = terminal.copy()
    for _ in range(horizon):
        value = matrix @ value
    return value


def binomial_mixture(
    trials: int,
    survival_probability: float,
    value_given_survivors: Callable[[int], float],
) -> float:
    """Exact expectation over a binomial number of surviving components."""

    if trials < 0 or not 0 <= survival_probability <= 1:
        raise ValidationError("invalid binomial parameters")
    from scipy.stats import binom

    return float(
        sum(
            binom.pmf(survivors, trials, survival_probability) * float(value_given_survivors(survivors))
            for survivors in range(trials + 1)
        )
    )
