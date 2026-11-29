"""Monte Carlo, first-passage, variance-reduction, and analytic simulation."""

from .analytic import (
    backward_event_probability,
    binomial_mixture,
    event_probability_by_absorption,
    finite_horizon_expected_reward,
    propagate_distribution,
)
from .monte_carlo import (
    antithetic_uniform_estimate,
    common_random_numbers_difference,
    control_variate_estimate,
    estimate_probability,
    first_passage_replications,
    first_passage_time,
    monte_carlo_estimate,
    simulate_until_precision,
)

__all__ = [
    "antithetic_uniform_estimate",
    "backward_event_probability",
    "binomial_mixture",
    "common_random_numbers_difference",
    "control_variate_estimate",
    "estimate_probability",
    "event_probability_by_absorption",
    "finite_horizon_expected_reward",
    "first_passage_replications",
    "first_passage_time",
    "monte_carlo_estimate",
    "propagate_distribution",
    "simulate_until_precision",
]
