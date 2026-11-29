"""Autocorrelation, autoregressive regression, model selection, and forecasts."""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Sequence

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from .._utils import as_1d, get_rng
from ..exceptions import ValidationError
from .regression import RegressionResult, fit_linear_regression


@dataclass(slots=True)
class ARModel:
    """Fitted autoregressive model backed by an OLS regression result."""

    order: int
    include_trend: bool
    regression: RegressionResult
    history: NDArray[np.float64]
    start_time: int

    @property
    def residual_standard_deviation(self) -> float:
        return self.regression.residual_standard_deviation

    def forecast(
        self,
        steps: int,
        *,
        confidence: float = 0.95,
        simulations: int = 5_000,
        seed: int | np.random.Generator | None = None,
    ) -> pd.DataFrame:
        """Recursive forecast with simulation intervals for accumulated uncertainty."""

        if steps < 1 or simulations < 100:
            raise ValidationError("steps must be positive and simulations at least 100")
        if not 0 < confidence < 1:
            raise ValidationError("confidence must lie in (0, 1)")
        coefficients = self.regression.coefficients
        intercept = float(coefficients.get("intercept", 0.0))
        trend = float(coefficients.get("time", 0.0))
        lag_coefficients = np.asarray([coefficients[f"lag{lag}"] for lag in range(1, self.order + 1)])
        future_times = np.arange(self.start_time + self.history.size, self.start_time + self.history.size + steps)

        def recurse(noise: NDArray[np.float64]) -> NDArray[np.float64]:
            values = list(map(float, self.history))
            output = np.empty(steps, dtype=float)
            for index, time in enumerate(future_times):
                lags = np.asarray([values[-lag] for lag in range(1, self.order + 1)])
                value = intercept + trend * time + float(lag_coefficients @ lags) + noise[index]
                values.append(value)
                output[index] = value
            return output

        point = recurse(np.zeros(steps))
        rng = get_rng(seed)
        noises = rng.normal(0.0, self.residual_standard_deviation, size=(simulations, steps))
        paths = np.vstack([recurse(row) for row in noises])
        alpha = (1 - confidence) / 2
        lower, upper = np.quantile(paths, [alpha, 1 - alpha], axis=0)
        return pd.DataFrame(
            {"time": future_times, "forecast": point, "lower": lower, "upper": upper}
        ).set_index("time")


def autocovariance(series: ArrayLike, max_lag: int | None = None, *, demean: bool = True) -> NDArray[np.float64]:
    """Return the biased sample autocovariance sequence through ``max_lag``."""

    values = as_1d(series, name="series")
    if max_lag is None:
        max_lag = min(values.size - 1, 40)
    if max_lag < 0 or max_lag >= values.size:
        raise ValidationError("max_lag must satisfy 0 <= max_lag < len(series)")
    centered = values - values.mean() if demean else values
    return np.asarray(
        [np.dot(centered[: values.size - lag], centered[lag:]) / values.size for lag in range(max_lag + 1)]
    )


def autocorrelation(series: ArrayLike, max_lag: int | None = None) -> NDArray[np.float64]:
    """Normalize the autocovariance sequence to lag-zero value one."""

    covariance = autocovariance(series, max_lag=max_lag)
    if covariance[0] <= 0:
        return np.concatenate([[1.0], np.zeros(covariance.size - 1)])
    return covariance / covariance[0]


def fit_ar(
    series: ArrayLike,
    order: int,
    *,
    include_trend: bool = True,
    start_time: int = 0,
) -> ARModel:
    """Fit ``X_t = a + b t + Σ c_i X_{t-i} + ε_t`` by OLS."""

    values = as_1d(series, name="series")
    if order < 1 or values.size <= 2 * order + int(include_trend) + 1:
        raise ValidationError("series is too short for the requested AR order")
    response = values[order:]
    columns: list[NDArray[np.float64]] = []
    names: list[str] = []
    if include_trend:
        columns.append(np.arange(start_time + order, start_time + values.size, dtype=float))
        names.append("time")
    for lag in range(1, order + 1):
        columns.append(values[order - lag : values.size - lag])
        names.append(f"lag{lag}")
    predictors = np.column_stack(columns)
    regression = fit_linear_regression(predictors, response, add_intercept=True, feature_names=names)
    return ARModel(order, include_trend, regression, values.copy(), start_time)


def select_ar_order(
    series: ArrayLike,
    max_order: int,
    *,
    include_trend: bool = True,
    criterion: str = "bic",
) -> pd.DataFrame:
    """Compare AR orders using BIC, AIC, or adjusted R-squared."""

    if max_order < 1:
        raise ValidationError("max_order must be positive")
    rows: list[dict[str, float | int]] = []
    for order in range(1, max_order + 1):
        model = fit_ar(series, order, include_trend=include_trend)
        residuals = model.regression.residuals
        n = residuals.size
        k = model.regression.coefficients.size
        rss = float(residuals @ residuals)
        aic = n * np.log(rss / n) + 2 * k
        bic = n * np.log(rss / n) + k * np.log(n)
        rows.append(
            {
                "order": order,
                "aic": aic,
                "bic": bic,
                "adjusted_r_squared": model.regression.adjusted_r_squared,
                "residual_std": model.regression.residual_standard_deviation,
            }
        )
    frame = pd.DataFrame(rows).set_index("order")
    if criterion not in frame.columns:
        raise ValidationError("criterion must be 'aic', 'bic', 'adjusted_r_squared', or 'residual_std'")
    ascending = criterion != "adjusted_r_squared"
    frame["selected"] = False
    best = frame[criterion].idxmin() if ascending else frame[criterion].idxmax()
    frame.loc[best, "selected"] = True
    return frame


def linear_detrend(series: ArrayLike) -> tuple[NDArray[np.float64], RegressionResult]:
    """Remove an OLS linear trend and return residuals with the fitted model."""

    values = as_1d(series, name="series")
    time = np.arange(values.size, dtype=float)
    regression = fit_linear_regression(time, values, feature_names=["time"])
    return regression.residuals.copy(), regression


def change_point_sse(series: ArrayLike, *, min_segment: int = 5) -> pd.DataFrame:
    """Scan a single change point using two independent linear trends."""

    values = as_1d(series, name="series")
    if min_segment < 2 or values.size < 2 * min_segment:
        raise ValidationError("series is too short for the requested minimum segment")
    rows: list[tuple[int, float]] = []
    for split in range(min_segment, values.size - min_segment + 1):
        left_time = np.arange(split, dtype=float)
        right_time = np.arange(split, values.size, dtype=float)
        left = fit_linear_regression(left_time, values[:split], feature_names=["time"])
        right = fit_linear_regression(right_time, values[split:], feature_names=["time"])
        sse = float(left.residuals @ left.residuals + right.residuals @ right.residuals)
        rows.append((split, sse))
    frame = pd.DataFrame(rows, columns=["split", "sse"]).set_index("split")
    frame["best"] = False
    frame.loc[frame["sse"].idxmin(), "best"] = True
    return frame
