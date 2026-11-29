import numpy as np

from applied_modeling.simulation import (
    antithetic_uniform_estimate,
    backward_event_probability,
    binomial_mixture,
    common_random_numbers_difference,
    control_variate_estimate,
    estimate_probability,
    event_probability_by_absorption,
    finite_horizon_expected_reward,
    first_passage_replications,
    first_passage_time,
    monte_carlo_estimate,
    propagate_distribution,
    simulate_until_precision,
)


def test_monte_carlo_mean_probability_and_precision():
    mean = monte_carlo_estimate(lambda rng, n: rng.normal(2, 3, size=n), 20000, seed=9)
    assert abs(mean.estimate - 2) < 0.06
    probability = estimate_probability(lambda rng, n: rng.random(n) < 0.3, 20000, seed=9)
    assert abs(probability.estimate - 0.3) < 0.015
    precise = simulate_until_precision(
        lambda rng, n: rng.normal(size=n),
        target_half_width=0.05,
        batch_size=1000,
        min_samples=2000,
        max_samples=10000,
        seed=9,
    )
    assert precise.metadata["reached_target"]


def test_variance_reduction_tools():
    antithetic = antithetic_uniform_estimate(lambda u: u, 1000, seed=10)
    assert abs(antithetic.estimate - 0.5) < 1e-12
    rng = np.random.default_rng(10)
    x = rng.normal(size=10000)
    y = 3 * x + rng.normal(scale=0.1, size=10000)
    controlled = control_variate_estimate(y, x, 0.0)
    assert controlled.standard_error < y.std(ddof=1) / np.sqrt(y.size) / 10
    difference = common_random_numbers_difference(lambda u: u, lambda u: 2 * u, 10000, seed=10)
    assert abs(difference.estimate - 0.5) < 0.01


def test_first_passage_tools():
    step = lambda state, rng: state + (1 if rng.random() < 0.6 else -1)
    time, state = first_passage_time(step, 0, lambda x: x >= 3, max_steps=10000, seed=11)
    assert 0 < time <= 10000 and state >= 3
    runs = first_passage_replications(step, 0, lambda x: x >= 2, replications=100, max_steps=10000, seed=11)
    assert len(runs) == 100


def test_analytic_probability_propagation_and_rewards():
    P = np.array([[0.8, 0.2], [0.1, 0.9]])
    frame = propagate_distribution([1, 0], P, 10, state_names=["a", "b"])
    assert np.allclose(frame.sum(axis=1), 1)
    absorbing = np.array([[0.5, 0.5], [0, 1]])
    probability = event_probability_by_absorption([1, 0], absorbing, [1], 3)
    assert np.isclose(probability, 0.875)
    reward = finite_horizon_expected_reward([1, 0], P, [1, 2], 2)
    assert reward > 3
    values = backward_event_probability(P, [0, 1], 2)
    assert np.allclose(values, P @ P @ [0, 1])


def test_binomial_mixture():
    value = binomial_mixture(2, 0.5, lambda survivors: survivors)
    assert np.isclose(value, 1)
