"""Monte Carlo estimation and exact finite-state propagation."""

import numpy as np

from applied_modeling.simulation import (
    estimate_probability,
    event_probability_by_absorption,
    finite_horizon_expected_reward,
)


run_probability = estimate_probability(
    lambda rng, n: np.array(
        [any(np.all(week[index : index + 3]) for index in range(5)) for week in rng.random((n, 7)) < 0.5]
    ),
    samples=20_000,
    seed=1,
)
assert 0.35 < run_probability.estimate < 0.45

transition = np.array(
    [
        [0.5, 0.5, 0.0],
        [0.0, 0.5, 0.5],
        [0.0, 0.0, 1.0],
    ]
)
exact = event_probability_by_absorption([1, 0, 0], transition, [2], horizon=10)
reward = finite_horizon_expected_reward([1, 0, 0], transition, [0, 1, 5], horizon=10, discount=0.95)

print(f"Monte Carlo estimate: {run_probability.estimate:.4f}")
print(f"95% interval: {run_probability.confidence_interval}")
print(f"exact event probability by step 10: {exact:.4f}")
print(f"discounted expected reward: {reward:.4f}")
