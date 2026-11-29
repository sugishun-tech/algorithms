import numpy as np
from scipy import stats

from applied_modeling.probability import (
    DiscreteDistribution,
    bayes_update,
    bootstrap_interval,
    clt_experiment,
    conditional_probability,
    empirical_cdf,
    exponential_waiting_times,
    inverse_transform_sample,
    mean_confidence_interval,
    moment_from_density,
    poisson_arrival_times,
    proportion_confidence_interval,
    strong_law_path,
)


def test_discrete_distribution_moments_sampling_and_convolution():
    coin = DiscreteDistribution([0, 1], [0.5, 0.5])
    assert coin.mean == 0.5
    assert coin.variance == 0.25
    two = coin.convolve(coin)
    assert np.allclose(two.values, [0, 1, 2])
    assert np.allclose(two.probabilities, [0.25, 0.5, 0.25])
    assert abs(coin.sample(10000, seed=1).mean() - 0.5) < 0.02


def test_probability_helpers():
    assert conditional_probability(0.2, 0.5) == 0.4
    posterior = bayes_update([0.5, 0.5], [0.9, 0.1])
    assert np.allclose(posterior, [0.9, 0.1])


def test_continuous_distribution_helpers():
    second = moment_from_density(stats.norm().pdf, 2)
    assert abs(second - 1) < 1e-8
    samples = inverse_transform_sample(stats.norm().ppf, 10000, seed=2)
    assert abs(samples.mean()) < 0.03
    waiting = exponential_waiting_times(2.0, 10000, seed=2)
    assert abs(waiting.mean() - 0.5) < 0.02
    arrivals = poisson_arrival_times(5.0, 10.0, seed=2)
    assert arrivals.size > 25
    assert np.all(np.diff(arrivals) > 0)


def test_confidence_intervals_and_ecdf():
    sample = np.arange(1, 11)
    interval = mean_confidence_interval(sample)
    assert interval.lower < sample.mean() < interval.upper
    proportion = proportion_confidence_interval(50, 100)
    assert proportion.lower < 0.5 < proportion.upper
    x, p = empirical_cdf([3, 1, 2])
    assert np.allclose(x, [1, 2, 3])
    assert np.allclose(p, [1 / 3, 2 / 3, 1])


def test_clt_bootstrap_and_strong_law():
    experiment = clt_experiment(
        lambda rng, shape: rng.exponential(2.0, size=shape),
        sample_size=50,
        repetitions=5000,
        seed=3,
        theoretical_mean=2.0,
        theoretical_variance=4.0,
    )
    assert abs(experiment.empirical_mean - 2) < 0.03
    assert abs(experiment.empirical_standard_deviation - np.sqrt(4 / 50)) < 0.02
    interval = bootstrap_interval(np.arange(20), repetitions=500, seed=3)
    assert interval.lower < 9.5 < interval.upper
    path = strong_law_path(np.ones(10))
    assert np.allclose(path, 1)
