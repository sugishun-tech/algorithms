"""Discrete-time Markov chains and continuous-time Markov processes."""

from __future__ import annotations

from dataclasses import dataclass
from math import gcd
from collections import deque
from collections.abc import Sequence

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from scipy.linalg import expm
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from .._utils import as_1d, get_rng, validate_names
from ..exceptions import ValidationError


@dataclass(slots=True, frozen=True)
class AbsorptionResult:
    """Fundamental-matrix output for a finite absorbing Markov chain."""

    transient_states: tuple[str, ...]
    absorbing_states: tuple[str, ...]
    fundamental_matrix: NDArray[np.float64]
    absorption_probabilities: pd.DataFrame
    expected_steps: pd.Series


@dataclass(slots=True, frozen=True)
class MarkovPath:
    """Simulated state path for a discrete- or continuous-time Markov model."""

    times: NDArray[np.float64]
    states: NDArray[np.int64]
    state_names: tuple[str, ...]

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "time": self.times,
                "state": self.states,
                "state_name": [self.state_names[index] for index in self.states],
            }
        )


class MarkovChain:
    """Finite, row-stochastic discrete-time Markov chain."""

    def __init__(self, transition_matrix: ArrayLike, *, state_names: Sequence[str] | None = None) -> None:
        matrix = np.asarray(transition_matrix, dtype=float)
        if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
            raise ValidationError("transition_matrix must be square")
        if np.any(matrix < -1e-12) or not np.allclose(matrix.sum(axis=1), 1.0, atol=1e-10):
            raise ValidationError("transition_matrix must be nonnegative with rows summing to one")
        matrix = np.clip(matrix, 0.0, 1.0)
        matrix /= matrix.sum(axis=1, keepdims=True)
        self.transition_matrix = matrix
        self.size = matrix.shape[0]
        self.state_names = validate_names(state_names, self.size, prefix="state")

    def n_step(self, steps: int) -> NDArray[np.float64]:
        if steps < 0:
            raise ValidationError("steps must be nonnegative")
        return np.linalg.matrix_power(self.transition_matrix, steps)

    def evolve(self, initial_distribution: ArrayLike, steps: int) -> NDArray[np.float64]:
        distribution = self._distribution(initial_distribution)
        return distribution @ self.n_step(steps)

    def trajectory_of_distributions(self, initial_distribution: ArrayLike, steps: int) -> pd.DataFrame:
        if steps < 0:
            raise ValidationError("steps must be nonnegative")
        current = self._distribution(initial_distribution)
        output = np.empty((steps + 1, self.size), dtype=float)
        output[0] = current
        for index in range(steps):
            output[index + 1] = output[index] @ self.transition_matrix
        frame = pd.DataFrame(output, columns=self.state_names)
        frame.index.name = "step"
        return frame

    def stationary_distribution(self) -> pd.Series:
        """Return one normalized stationary distribution."""

        system = np.vstack([self.transition_matrix.T - np.eye(self.size), np.ones(self.size)])
        rhs = np.concatenate([np.zeros(self.size), [1.0]])
        solution, *_ = np.linalg.lstsq(system, rhs, rcond=None)
        solution[np.abs(solution) < 1e-14] = 0.0
        if np.any(solution < -1e-8):
            raise ValidationError("failed to obtain a nonnegative stationary distribution")
        solution = np.clip(solution, 0.0, None)
        solution /= solution.sum()
        return pd.Series(solution, index=self.state_names, name="stationary_probability")

    def is_irreducible(self) -> bool:
        adjacency = csr_matrix(self.transition_matrix > 0)
        count, _ = connected_components(adjacency, directed=True, connection="strong")
        return count == 1

    def period(self) -> int | None:
        """Return the common period for an irreducible chain."""

        if not self.is_irreducible():
            return None
        adjacency = self.transition_matrix > 0
        distances = np.full(self.size, -1, dtype=int)
        distances[0] = 0
        queue: deque[int] = deque([0])
        while queue:
            source = queue.popleft()
            for target in np.flatnonzero(adjacency[source]):
                if distances[target] < 0:
                    distances[target] = distances[source] + 1
                    queue.append(int(target))
        divisor = 0
        for source, target in zip(*np.nonzero(adjacency), strict=True):
            divisor = gcd(divisor, int(distances[source] + 1 - distances[target]))
        return abs(divisor) or 1

    def is_ergodic(self) -> bool:
        return self.is_irreducible() and self.period() == 1

    def simulate(
        self,
        initial_state: int,
        *,
        steps: int,
        seed: int | np.random.Generator | None = None,
    ) -> MarkovPath:
        if initial_state < 0 or initial_state >= self.size or steps < 0:
            raise ValidationError("invalid initial state or step count")
        rng = get_rng(seed)
        states = np.empty(steps + 1, dtype=int)
        states[0] = initial_state
        for index in range(steps):
            states[index + 1] = rng.choice(self.size, p=self.transition_matrix[states[index]])
        return MarkovPath(np.arange(steps + 1, dtype=float), states, self.state_names)

    def absorption_analysis(self) -> AbsorptionResult:
        diagonal = np.diag(self.transition_matrix)
        absorbing = [
            index
            for index in range(self.size)
            if np.isclose(diagonal[index], 1.0) and np.isclose(self.transition_matrix[index].sum() - diagonal[index], 0.0)
        ]
        if not absorbing:
            raise ValidationError("chain has no absorbing states")
        transient = [index for index in range(self.size) if index not in absorbing]
        Q = self.transition_matrix[np.ix_(transient, transient)]
        R = self.transition_matrix[np.ix_(transient, absorbing)]
        N = np.linalg.inv(np.eye(len(transient)) - Q)
        B = N @ R
        expected = N @ np.ones(len(transient))
        transient_names = tuple(self.state_names[index] for index in transient)
        absorbing_names = tuple(self.state_names[index] for index in absorbing)
        return AbsorptionResult(
            transient_names,
            absorbing_names,
            N,
            pd.DataFrame(B, index=transient_names, columns=absorbing_names),
            pd.Series(expected, index=transient_names, name="expected_steps_to_absorption"),
        )

    def hitting_probabilities(self, targets: Sequence[int]) -> pd.Series:
        target_set = sorted(set(map(int, targets)))
        if not target_set or any(index < 0 or index >= self.size for index in target_set):
            raise ValidationError("targets must contain valid states")
        non_targets = [index for index in range(self.size) if index not in target_set]
        probabilities = np.ones(self.size, dtype=float)
        if non_targets:
            Q = self.transition_matrix[np.ix_(non_targets, non_targets)]
            r = self.transition_matrix[np.ix_(non_targets, target_set)].sum(axis=1)
            solution, *_ = np.linalg.lstsq(np.eye(len(non_targets)) - Q, r, rcond=None)
            probabilities[non_targets] = np.clip(solution, 0.0, 1.0)
        return pd.Series(probabilities, index=self.state_names, name="hitting_probability")

    def mean_first_passage_times(self, targets: Sequence[int]) -> pd.Series:
        target_set = sorted(set(map(int, targets)))
        probabilities = self.hitting_probabilities(target_set).to_numpy()
        non_targets = [index for index in range(self.size) if index not in target_set]
        result = np.zeros(self.size, dtype=float)
        reachable = [index for index in non_targets if probabilities[index] >= 1 - 1e-9]
        unreachable = [index for index in non_targets if index not in reachable]
        result[unreachable] = np.inf
        if reachable:
            Q = self.transition_matrix[np.ix_(reachable, reachable)]
            times = np.linalg.solve(np.eye(len(reachable)) - Q, np.ones(len(reachable)))
            result[reachable] = times
        return pd.Series(result, index=self.state_names, name="mean_first_passage_time")

    def _distribution(self, value: ArrayLike) -> NDArray[np.float64]:
        distribution = as_1d(value, name="initial_distribution")
        if distribution.size != self.size or np.any(distribution < 0) or not np.isclose(distribution.sum(), 1.0):
            raise ValidationError("initial_distribution must be a probability vector of the correct size")
        return distribution


class ContinuousTimeMarkovChain:
    """Finite continuous-time Markov chain with generator matrix ``Q``."""

    def __init__(self, generator: ArrayLike, *, state_names: Sequence[str] | None = None) -> None:
        matrix = np.asarray(generator, dtype=float)
        if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
            raise ValidationError("generator must be square")
        off_diagonal = matrix.copy()
        np.fill_diagonal(off_diagonal, 0.0)
        if np.any(off_diagonal < -1e-12) or not np.allclose(matrix.sum(axis=1), 0.0, atol=1e-10):
            raise ValidationError("generator must have nonnegative off-diagonals and zero row sums")
        if np.any(np.diag(matrix) > 1e-12):
            raise ValidationError("generator diagonal entries must be nonpositive")
        self.generator = matrix
        self.size = matrix.shape[0]
        self.state_names = validate_names(state_names, self.size, prefix="state")

    def transition(self, time: float) -> NDArray[np.float64]:
        if time < 0:
            raise ValidationError("time must be nonnegative")
        matrix = expm(self.generator * float(time))
        matrix[np.abs(matrix) < 1e-15] = 0.0
        return matrix

    def evolve(self, initial_distribution: ArrayLike, time: float) -> NDArray[np.float64]:
        distribution = as_1d(initial_distribution, name="initial_distribution")
        if distribution.size != self.size or np.any(distribution < 0) or not np.isclose(distribution.sum(), 1.0):
            raise ValidationError("initial_distribution must be a valid probability vector")
        return distribution @ self.transition(time)

    def stationary_distribution(self) -> pd.Series:
        system = np.vstack([self.generator.T, np.ones(self.size)])
        rhs = np.concatenate([np.zeros(self.size), [1.0]])
        solution, *_ = np.linalg.lstsq(system, rhs, rcond=None)
        solution = np.clip(solution, 0.0, None)
        solution /= solution.sum()
        return pd.Series(solution, index=self.state_names, name="stationary_probability")

    def simulate(
        self,
        initial_state: int,
        horizon: float,
        *,
        seed: int | np.random.Generator | None = None,
    ) -> MarkovPath:
        if initial_state < 0 or initial_state >= self.size or horizon < 0:
            raise ValidationError("invalid initial state or horizon")
        rng = get_rng(seed)
        times = [0.0]
        states = [int(initial_state)]
        time = 0.0
        state = int(initial_state)
        while time < horizon:
            rate = -self.generator[state, state]
            if rate <= 0:
                break
            holding = float(rng.exponential(1.0 / rate))
            if time + holding > horizon:
                break
            probabilities = self.generator[state].copy()
            probabilities[state] = 0.0
            probabilities /= rate
            state = int(rng.choice(self.size, p=probabilities))
            time += holding
            times.append(time)
            states.append(state)
        if times[-1] < horizon:
            times.append(float(horizon))
            states.append(state)
        return MarkovPath(np.asarray(times), np.asarray(states, dtype=int), self.state_names)
