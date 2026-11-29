"""Continuous/discrete systems, stability, simulation, and chaos."""

import numpy as np

from applied_modeling.dynamics import (
    ContinuousSystem,
    DiscreteSystem,
    bifurcation_data,
    lyapunov_exponent_map,
)


def logistic_rhs(_time, state):
    population = state[0]
    return np.array([0.8 * population * (1 - population / 1000)])


continuous = ContinuousSystem(logistic_rhs, 1, state_names=["population"])
equilibrium = continuous.equilibrium([900])
trajectory = continuous.simulate([20], (0, 20), t_eval=np.linspace(0, 20, 201))
assert equilibrium.success and equilibrium.stability.stable is True
assert trajectory.final_state[0] > 999

r = 3.2
discrete = DiscreteSystem(lambda state: np.array([r * state[0] * (1 - state[0])]), 1, state_names=["population_fraction"])
discrete_path = discrete.simulate([0.2], steps=100)
assert 0 <= discrete_path.final_state[0] <= 1

logistic_map = lambda parameter: lambda value: parameter * value * (1 - value)
lyapunov = lyapunov_exponent_map(logistic_map(4.0), lambda value: 4 * (1 - 2 * value), 0.123)
bifurcation = bifurcation_data(logistic_map, np.linspace(2.8, 4.0, 50), keep=20)
assert lyapunov > 0
assert len(bifurcation) == 1000

print(f"continuous equilibrium: {equilibrium.point[0]:.3f}")
print(f"continuous classification: {equilibrium.stability.classification}")
print(f"logistic-map Lyapunov exponent: {lyapunov:.3f}")
