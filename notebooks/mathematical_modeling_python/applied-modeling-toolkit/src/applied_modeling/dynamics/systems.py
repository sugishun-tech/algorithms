"""High-level continuous and discrete dynamical-system abstractions."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import root

from .._utils import as_1d, deduplicate_rows, numerical_jacobian, validate_names
from ..exceptions import ConvergenceError, ValidationError
from ..results import SimulationResult, StabilityResult
from .simulation import euler, rk4, simulate_discrete, solve_ode
from .stability import continuous_stability, discrete_stability


@dataclass(slots=True)
class EquilibriumResult:
    """Numerically located equilibrium with residual and local stability."""

    point: NDArray[np.float64]
    residual_norm: float
    success: bool
    message: str
    stability: StabilityResult | None = None


class ContinuousSystem:
    """Autonomous or non-autonomous ODE model ``x' = f(t, x)``."""

    def __init__(
        self,
        rhs: Callable[[float, NDArray[np.float64]], ArrayLike],
        dimension: int,
        *,
        state_names: Sequence[str] | None = None,
        jacobian: Callable[[NDArray[np.float64]], ArrayLike] | None = None,
    ) -> None:
        if dimension < 1:
            raise ValidationError("dimension must be positive")
        self.rhs = rhs
        self.dimension = int(dimension)
        self.state_names = validate_names(state_names, dimension, prefix="x")
        self._jacobian = jacobian

    def simulate(
        self,
        initial: ArrayLike,
        t_span: tuple[float, float],
        *,
        method: str = "RK45",
        t_eval: ArrayLike | None = None,
        steps: int | None = None,
        **options,
    ) -> SimulationResult:
        if method.lower() == "euler":
            if steps is None:
                raise ValidationError("steps is required for Euler integration")
            return euler(self.rhs, initial, t_span, steps=steps, state_names=self.state_names)
        if method.lower() in {"rk4", "runge-kutta", "runge_kutta"}:
            if steps is None:
                raise ValidationError("steps is required for RK4 integration")
            return rk4(self.rhs, initial, t_span, steps=steps, state_names=self.state_names)
        return solve_ode(
            self.rhs,
            initial,
            t_span,
            t_eval=t_eval,
            method=method,
            state_names=self.state_names,
            **options,
        )

    def jacobian(self, point: ArrayLike) -> NDArray[np.float64]:
        x = self._state(point)
        if self._jacobian is not None:
            matrix = np.asarray(self._jacobian(x), dtype=float)
        else:
            matrix = numerical_jacobian(lambda value: self.rhs(0.0, value), x)
        if matrix.shape != (self.dimension, self.dimension):
            raise ValidationError("Jacobian has the wrong shape")
        return matrix

    def equilibrium(self, initial_guess: ArrayLike, *, tolerance: float = 1e-10, raise_on_failure: bool = False) -> EquilibriumResult:
        guess = self._state(initial_guess)
        result = root(lambda value: np.asarray(self.rhs(0.0, value), dtype=float), guess)
        point = np.asarray(result.x, dtype=float)
        residual_norm = float(np.linalg.norm(self.rhs(0.0, point), ord=np.inf))
        success = bool(result.success and residual_norm <= max(tolerance, 1e-8))
        if raise_on_failure and not success:
            raise ConvergenceError(str(result.message))
        stability = continuous_stability(self.jacobian(point)) if success else None
        return EquilibriumResult(point, residual_norm, success, str(result.message), stability)

    def find_equilibria(self, initial_guesses: Sequence[ArrayLike], *, tolerance: float = 1e-8) -> list[EquilibriumResult]:
        candidates = [self.equilibrium(guess, tolerance=tolerance) for guess in initial_guesses]
        points = deduplicate_rows([item.point for item in candidates if item.success], atol=tolerance, rtol=tolerance)
        return [self.equilibrium(point, tolerance=tolerance) for point in points]

    def vector_field(self, points: ArrayLike, *, time: float = 0.0) -> NDArray[np.float64]:
        array = np.asarray(points, dtype=float)
        if array.ndim == 1:
            array = array.reshape(1, -1)
        if array.ndim != 2 or array.shape[1] != self.dimension:
            raise ValidationError("points has the wrong shape")
        return np.vstack([np.asarray(self.rhs(time, point), dtype=float) for point in array])

    def _state(self, value: ArrayLike) -> NDArray[np.float64]:
        state = as_1d(value, name="state")
        if state.size != self.dimension:
            raise ValidationError(f"state must have dimension {self.dimension}")
        return state


class DiscreteSystem:
    """Discrete system ``x[n+1] = G(x[n])``."""

    def __init__(
        self,
        update: Callable[[NDArray[np.float64]], ArrayLike],
        dimension: int,
        *,
        state_names: Sequence[str] | None = None,
        jacobian: Callable[[NDArray[np.float64]], ArrayLike] | None = None,
    ) -> None:
        if dimension < 1:
            raise ValidationError("dimension must be positive")
        self.update = update
        self.dimension = int(dimension)
        self.state_names = validate_names(state_names, dimension, prefix="x")
        self._jacobian = jacobian

    @classmethod
    def from_increment(
        cls,
        increment: Callable[[NDArray[np.float64]], ArrayLike],
        dimension: int,
        **kwargs,
    ) -> "DiscreteSystem":
        return cls(lambda state: state + np.asarray(increment(state), dtype=float), dimension, **kwargs)

    def simulate(self, initial: ArrayLike, *, steps: int, time_step: float = 1.0) -> SimulationResult:
        return simulate_discrete(
            self.update,
            initial,
            steps=steps,
            time_step=time_step,
            state_names=self.state_names,
        )

    def jacobian(self, point: ArrayLike) -> NDArray[np.float64]:
        x = self._state(point)
        if self._jacobian is not None:
            matrix = np.asarray(self._jacobian(x), dtype=float)
        else:
            matrix = numerical_jacobian(self.update, x)
        if matrix.shape != (self.dimension, self.dimension):
            raise ValidationError("Jacobian has the wrong shape")
        return matrix

    def equilibrium(self, initial_guess: ArrayLike, *, tolerance: float = 1e-10, raise_on_failure: bool = False) -> EquilibriumResult:
        guess = self._state(initial_guess)
        result = root(lambda value: np.asarray(self.update(value), dtype=float) - value, guess)
        point = np.asarray(result.x, dtype=float)
        residual_norm = float(np.linalg.norm(np.asarray(self.update(point)) - point, ord=np.inf))
        success = bool(result.success and residual_norm <= max(tolerance, 1e-8))
        if raise_on_failure and not success:
            raise ConvergenceError(str(result.message))
        stability = discrete_stability(self.jacobian(point)) if success else None
        return EquilibriumResult(point, residual_norm, success, str(result.message), stability)

    def find_equilibria(self, initial_guesses: Sequence[ArrayLike], *, tolerance: float = 1e-8) -> list[EquilibriumResult]:
        candidates = [self.equilibrium(guess, tolerance=tolerance) for guess in initial_guesses]
        points = deduplicate_rows([item.point for item in candidates if item.success], atol=tolerance, rtol=tolerance)
        return [self.equilibrium(point, tolerance=tolerance) for point in points]

    def phase_table(self, initial: ArrayLike, *, steps: int) -> pd.DataFrame:
        return self.simulate(initial, steps=steps).to_frame()

    def _state(self, value: ArrayLike) -> NDArray[np.float64]:
        state = as_1d(value, name="state")
        if state.size != self.dimension:
            raise ValidationError(f"state must have dimension {self.dimension}")
        return state
