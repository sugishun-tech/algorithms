"""Simulation algorithms for continuous and discrete dynamical systems."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import solve_ivp

from .._utils import as_1d, validate_names
from ..exceptions import ConvergenceError, ValidationError
from ..results import SimulationResult

RHS = Callable[[float, NDArray[np.float64]], ArrayLike]
Update = Callable[[NDArray[np.float64]], ArrayLike]


def euler(
    rhs: RHS,
    initial: ArrayLike,
    t_span: tuple[float, float],
    *,
    steps: int,
    state_names: Sequence[str] | None = None,
) -> SimulationResult:
    """Explicit Euler integration for a first-order ODE system."""

    if steps < 1:
        raise ValidationError("steps must be positive")
    t0, tf = map(float, t_span)
    if not t0 < tf:
        raise ValidationError("t_span must satisfy t0 < tf")
    x0 = as_1d(initial, name="initial")
    names = validate_names(state_names, x0.size, prefix="x")
    time = np.linspace(t0, tf, steps + 1)
    h = (tf - t0) / steps
    states = np.empty((steps + 1, x0.size), dtype=float)
    states[0] = x0
    for index in range(steps):
        derivative = np.asarray(rhs(time[index], states[index]), dtype=float).reshape(-1)
        if derivative.size != x0.size or not np.all(np.isfinite(derivative)):
            raise ValidationError("rhs returned invalid state derivative")
        states[index + 1] = states[index] + h * derivative
    return SimulationResult(time, states, names, {"method": "euler", "step_size": h, "steps": steps})


def rk4(
    rhs: RHS,
    initial: ArrayLike,
    t_span: tuple[float, float],
    *,
    steps: int,
    state_names: Sequence[str] | None = None,
) -> SimulationResult:
    """Classical fourth-order Runge-Kutta integration."""

    if steps < 1:
        raise ValidationError("steps must be positive")
    t0, tf = map(float, t_span)
    if not t0 < tf:
        raise ValidationError("t_span must satisfy t0 < tf")
    x0 = as_1d(initial, name="initial")
    names = validate_names(state_names, x0.size, prefix="x")
    time = np.linspace(t0, tf, steps + 1)
    h = (tf - t0) / steps
    states = np.empty((steps + 1, x0.size), dtype=float)
    states[0] = x0
    for index in range(steps):
        t = time[index]
        x = states[index]
        k1 = np.asarray(rhs(t, x), dtype=float)
        k2 = np.asarray(rhs(t + h / 2, x + h * k1 / 2), dtype=float)
        k3 = np.asarray(rhs(t + h / 2, x + h * k2 / 2), dtype=float)
        k4 = np.asarray(rhs(t + h, x + h * k3), dtype=float)
        for value in (k1, k2, k3, k4):
            if value.shape != x.shape or not np.all(np.isfinite(value)):
                raise ValidationError("rhs returned invalid state derivative")
        states[index + 1] = x + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
    return SimulationResult(time, states, names, {"method": "rk4", "step_size": h, "steps": steps})


def solve_ode(
    rhs: RHS,
    initial: ArrayLike,
    t_span: tuple[float, float],
    *,
    t_eval: ArrayLike | None = None,
    method: str = "RK45",
    state_names: Sequence[str] | None = None,
    dense_output: bool = False,
    events=None,
    raise_on_failure: bool = True,
    **options,
) -> SimulationResult:
    """Adaptive ODE integration through :func:`scipy.integrate.solve_ivp`."""

    x0 = as_1d(initial, name="initial")
    names = validate_names(state_names, x0.size, prefix="x")
    if t_eval is not None:
        evaluation_times = as_1d(t_eval, name="t_eval")
    else:
        evaluation_times = None
    result = solve_ivp(
        rhs,
        tuple(map(float, t_span)),
        x0,
        t_eval=evaluation_times,
        method=method,
        dense_output=dense_output,
        events=events,
        **options,
    )
    if raise_on_failure and not result.success:
        raise ConvergenceError(str(result.message))
    return SimulationResult(
        np.asarray(result.t, dtype=float),
        np.asarray(result.y.T, dtype=float),
        names,
        {
            "method": method,
            "success": bool(result.success),
            "message": str(result.message),
            "function_evaluations": int(result.nfev),
            "raw": result,
        },
    )


def simulate_discrete(
    update: Update,
    initial: ArrayLike,
    *,
    steps: int,
    start_time: float = 0.0,
    time_step: float = 1.0,
    state_names: Sequence[str] | None = None,
) -> SimulationResult:
    """Iterate ``x[n+1] = update(x[n])``."""

    if steps < 0:
        raise ValidationError("steps must be nonnegative")
    if time_step <= 0:
        raise ValidationError("time_step must be positive")
    x0 = as_1d(initial, name="initial")
    names = validate_names(state_names, x0.size, prefix="x")
    states = np.empty((steps + 1, x0.size), dtype=float)
    states[0] = x0
    for index in range(steps):
        next_state = np.asarray(update(states[index]), dtype=float).reshape(-1)
        if next_state.size != x0.size or not np.all(np.isfinite(next_state)):
            raise ValidationError("update returned an invalid state")
        states[index + 1] = next_state
    time = start_time + time_step * np.arange(steps + 1, dtype=float)
    return SimulationResult(time, states, names, {"method": "discrete_iteration", "steps": steps, "time_step": time_step})


def convergence_study(
    integrator: Callable[..., SimulationResult],
    rhs: RHS,
    initial: ArrayLike,
    t_span: tuple[float, float],
    step_counts: Sequence[int],
    *,
    reference: ArrayLike | None = None,
    state_names: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Compare final states across discretizations and estimate empirical order."""

    counts = [int(value) for value in step_counts]
    if len(counts) < 2 or any(value < 1 for value in counts):
        raise ValidationError("step_counts must contain at least two positive integers")
    runs = [integrator(rhs, initial, t_span, steps=count, state_names=state_names) for count in counts]
    if reference is None:
        reference_state = runs[-1].final_state
    else:
        reference_state = as_1d(reference, name="reference")
    errors = [float(np.linalg.norm(run.final_state - reference_state, ord=np.inf)) for run in runs]
    step_sizes = [(t_span[1] - t_span[0]) / count for count in counts]
    order = [np.nan]
    for index in range(1, len(errors)):
        if errors[index] > 0 and errors[index - 1] > 0:
            order.append(np.log(errors[index - 1] / errors[index]) / np.log(step_sizes[index - 1] / step_sizes[index]))
        else:
            order.append(np.nan)
    return pd.DataFrame({"steps": counts, "step_size": step_sizes, "error": errors, "empirical_order": order})
