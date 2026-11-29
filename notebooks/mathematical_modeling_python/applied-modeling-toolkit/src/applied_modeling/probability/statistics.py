"""Sampling distributions, LLN/CLT experiments, intervals, and bootstrap."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import stats

from .._utils import as_1d, get_rng
from ..exceptions import ValidationError


@dataclass(slots=True, frozen=True)
class ConfidenceInterval:
    """Scalar estimate with standard error and two-sided interval."""

    estimate: float
    lower: float
    upper: float
    standard_error: float
    confidence: float
    method: str


@dataclass(slots=True, frozen=True)
class CLTExperiment:
    """Sampling distribution generated for a central-limit experiment."""

    sample_means: NDArray[np.float64]
    theoretical_mean: float | None
    theoretical_standard_error: float | None

    @property
    def empirical_mean(self) -> float:
        return float(np.mean(self.sample_means))

    @property
    def empirical_standard_deviation(self) -> float:
        return float(np.std(self.sample_means, ddof=1))


def mean_confidence_interval(sample: ArrayLike, *, confidence: float = 0.95) -> ConfidenceInterval:
    """Student-t confidence interval for a population mean."""

    values = as_1d(sample, name="sample")
    if values.size < 2:
        raise ValidationError("at least two observations are required")
    if not 0 < confidence < 1:
        raise ValidationError("confidence must lie in (0, 1)")
    estimate = float(values.mean())
    standard_error = float(stats.sem(values))
    quantile = float(stats.t.ppf((1 + confidence) / 2, df=values.size - 1))
    half_width = quantile * standard_error
    return ConfidenceInterval(estimate, estimate - half_width, estimate + half_width, standard_error, confidence, "student_t")


def proportion_confidence_interval(
    successes: int,
    trials: int,
    *,
    confidence: float = 0.95,
    method: str = "wilson",
) -> ConfidenceInterval:
    """Wilson or normal confidence interval for a binomial proportion."""

    if trials <= 0 or successes < 0 or successes > trials:
        raise ValidationError("require 0 <= successes <= trials and trials > 0")
    if not 0 < confidence < 1:
        raise ValidationError("confidence must lie in (0, 1)")
    p = successes / trials
    z = float(stats.norm.ppf((1 + confidence) / 2))
    if method == "normal":
        se = np.sqrt(p * (1 - p) / trials)
        lower, upper = p - z * se, p + z * se
    elif method == "wilson":
        denominator = 1 + z * z / trials
        center = (p + z * z / (2 * trials)) / denominator
        half = z / denominator * np.sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials))
        lower, upper = center - half, center + half
        se = np.sqrt(p * (1 - p) / trials)
    else:
        raise ValidationError("method must be 'wilson' or 'normal'")
    return ConfidenceInterval(float(p), float(max(0, lower)), float(min(1, upper)), float(se), confidence, method)


def clt_experiment(
    sampler: Callable[[np.random.Generator, tuple[int, int]], ArrayLike],
    *,
    sample_size: int,
    repetitions: int,
    seed: int | np.random.Generator | None = None,
    theoretical_mean: float | None = None,
    theoretical_variance: float | None = None,
) -> CLTExperiment:
    """Simulate the sampling distribution of the sample mean."""

    if sample_size < 1 or repetitions < 1:
        raise ValidationError("sample_size and repetitions must be positive")
    rng = get_rng(seed)
    samples = np.asarray(sampler(rng, (repetitions, sample_size)), dtype=float)
    if samples.shape != (repetitions, sample_size):
        raise ValidationError("sampler must return shape (repetitions, sample_size)")
    standard_error = None
    if theoretical_variance is not None:
        if theoretical_variance < 0:
            raise ValidationError("theoretical_variance must be nonnegative")
        standard_error = float(np.sqrt(theoretical_variance / sample_size))
    return CLTExperiment(samples.mean(axis=1), theoretical_mean, standard_error)


def empirical_cdf(sample: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return sorted observations and right-continuous empirical probabilities."""

    values = np.sort(as_1d(sample, name="sample"))
    probabilities = np.arange(1, values.size + 1, dtype=float) / values.size
    return values, probabilities


def bootstrap_interval(
    sample: ArrayLike,
    statistic: Callable[[NDArray[np.float64]], float] = np.mean,
    *,
    repetitions: int = 5_000,
    confidence: float = 0.95,
    seed: int | np.random.Generator | None = None,
) -> ConfidenceInterval:
    """Percentile bootstrap confidence interval for a scalar statistic."""

    values = as_1d(sample, name="sample")
    if repetitions < 100:
        raise ValidationError("repetitions must be at least 100")
    if not 0 < confidence < 1:
        raise ValidationError("confidence must lie in (0, 1)")
    rng = get_rng(seed)
    indices = rng.integers(0, values.size, size=(repetitions, values.size))
    replicates = np.asarray([float(statistic(values[row])) for row in indices])
    alpha = (1 - confidence) / 2
    lower, upper = np.quantile(replicates, [alpha, 1 - alpha])
    estimate = float(statistic(values))
    se = float(np.std(replicates, ddof=1))
    return ConfidenceInterval(estimate, float(lower), float(upper), se, confidence, "bootstrap_percentile")


def strong_law_path(sample: ArrayLike) -> NDArray[np.float64]:
    """Running averages used to inspect convergence under the strong law."""

    values = as_1d(sample, name="sample")
    return np.cumsum(values) / np.arange(1, values.size + 1)
