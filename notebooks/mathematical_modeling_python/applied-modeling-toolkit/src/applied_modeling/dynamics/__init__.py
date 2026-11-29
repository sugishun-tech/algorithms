"""Dynamic systems, local stability, simulation, phase portraits, and chaos."""

from .chaos import (
    BoxCountingResult,
    bifurcation_data,
    box_counting_dimension,
    iterate_map,
    lyapunov_exponent_map,
    trajectory_separation,
)
from .phase import VectorFieldGrid, nullcline_values, vector_field_grid
from .simulation import convergence_study, euler, rk4, simulate_discrete, solve_ode
from .stability import (
    classify_linear_2d,
    continuous_linear_trajectory,
    continuous_stability,
    discrete_linear_trajectory,
    discrete_stability,
)
from .systems import ContinuousSystem, DiscreteSystem, EquilibriumResult

__all__ = [
    "BoxCountingResult",
    "ContinuousSystem",
    "DiscreteSystem",
    "EquilibriumResult",
    "VectorFieldGrid",
    "bifurcation_data",
    "box_counting_dimension",
    "classify_linear_2d",
    "continuous_linear_trajectory",
    "continuous_stability",
    "convergence_study",
    "discrete_linear_trajectory",
    "discrete_stability",
    "euler",
    "iterate_map",
    "lyapunov_exponent_map",
    "nullcline_values",
    "rk4",
    "simulate_discrete",
    "solve_ode",
    "trajectory_separation",
    "vector_field_grid",
]
