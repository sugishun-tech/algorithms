"""Ordinary least squares, diagnostics, and prediction intervals."""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Sequence

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from scipy import stats

from ..exceptions import ValidationError


@dataclass(slots=True)
class RegressionResult:
    """OLS coefficients, uncertainty, diagnostics, and prediction helpers."""

    coefficients: pd.Series
    standard_errors: pd.Series
    t_values: pd.Series
    p_values: pd.Series
    fitted_values: NDArray[np.float64]
    residuals: NDArray[np.float64]
    r_squared: float
    adjusted_r_squared: float
    residual_standard_deviation: float
    covariance: NDArray[np.float64]
    degrees_of_freedom: int
    design_matrix: NDArray[np.float64]
    response: NDArray[np.float64]
    add_intercept: bool
    feature_names: tuple[str, ...]

    def summary_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "coefficient": self.coefficients,
                "std_error": self.standard_errors,
                "t": self.t_values,
                "p_value": self.p_values,
            }
        )

    @property
    def leverage(self) -> NDArray[np.float64]:
        inverse = np.linalg.pinv(self.design_matrix.T @ self.design_matrix)
        return np.einsum("ij,jk,ik->i", self.design_matrix, inverse, self.design_matrix)

    @property
    def standardized_residuals(self) -> NDArray[np.float64]:
        denominator = self.residual_standard_deviation * np.sqrt(np.maximum(1 - self.leverage, np.finfo(float).eps))
        return self.residuals / denominator

    @property
    def cooks_distance(self) -> NDArray[np.float64]:
        p = self.design_matrix.shape[1]
        h = self.leverage
        denominator = p * self.residual_standard_deviation**2 * np.maximum((1 - h) ** 2, np.finfo(float).eps)
        return self.residuals**2 * h / denominator

    def predict(
        self,
        predictors: ArrayLike,
        *,
        confidence: float = 0.95,
        interval: str | None = None,
    ) -> pd.DataFrame:
        """Predict means and optional confidence/prediction intervals."""

        X = np.asarray(predictors, dtype=float)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        expected_features = len(self.feature_names)
        if X.ndim != 2 or X.shape[1] != expected_features:
            raise ValidationError(f"predictors must have {expected_features} columns")
        design = np.column_stack([np.ones(X.shape[0]), X]) if self.add_intercept else X
        mean = design @ self.coefficients.to_numpy()
        output = pd.DataFrame({"prediction": mean})
        if interval is None:
            return output
        if interval not in {"mean", "prediction"}:
            raise ValidationError("interval must be None, 'mean', or 'prediction'")
        if not 0 < confidence < 1:
            raise ValidationError("confidence must lie in (0, 1)")
        mean_variance = np.einsum("ij,jk,ik->i", design, self.covariance, design)
        if interval == "prediction":
            mean_variance = mean_variance + self.residual_standard_deviation**2
        quantile = stats.t.ppf((1 + confidence) / 2, self.degrees_of_freedom)
        half_width = quantile * np.sqrt(np.maximum(mean_variance, 0.0))
        output["lower"] = mean - half_width
        output["upper"] = mean + half_width
        return output


def fit_linear_regression(
    predictors: ArrayLike,
    response: ArrayLike,
    *,
    add_intercept: bool = True,
    feature_names: Sequence[str] | None = None,
) -> RegressionResult:
    """Fit an ordinary least-squares regression by stable least squares."""

    X = np.asarray(predictors, dtype=float)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    y = np.asarray(response, dtype=float).reshape(-1)
    if X.ndim != 2 or X.shape[0] != y.size or y.size == 0:
        raise ValidationError("predictors and response have incompatible shapes")
    if not np.all(np.isfinite(X)) or not np.all(np.isfinite(y)):
        raise ValidationError("regression data must be finite")
    names = tuple(feature_names) if feature_names is not None else tuple(f"x{index}" for index in range(X.shape[1]))
    if len(names) != X.shape[1] or len(set(names)) != len(names):
        raise ValidationError("feature_names must be unique and match predictor columns")
    design = np.column_stack([np.ones(X.shape[0]), X]) if add_intercept else X.copy()
    parameter_names = ("intercept", *names) if add_intercept else names
    if design.shape[0] <= design.shape[1]:
        raise ValidationError("more observations than fitted parameters are required")

    coefficients, *_ = np.linalg.lstsq(design, y, rcond=None)
    fitted = design @ coefficients
    residuals = y - fitted
    df = design.shape[0] - design.shape[1]
    rss = float(residuals @ residuals)
    sigma2 = rss / df
    covariance = sigma2 * np.linalg.pinv(design.T @ design)
    standard_errors = np.sqrt(np.diag(covariance))
    t_values = np.divide(coefficients, standard_errors, out=np.full_like(coefficients, np.nan), where=standard_errors > 0)
    p_values = 2 * stats.t.sf(np.abs(t_values), df)
    tss = float(np.sum((y - y.mean()) ** 2))
    r_squared = 1.0 - rss / tss if tss > 0 else 1.0
    adjusted = 1.0 - (1.0 - r_squared) * (y.size - 1) / df if y.size > 1 else r_squared
    return RegressionResult(
        pd.Series(coefficients, index=parameter_names, name="coefficient"),
        pd.Series(standard_errors, index=parameter_names, name="std_error"),
        pd.Series(t_values, index=parameter_names, name="t"),
        pd.Series(p_values, index=parameter_names, name="p_value"),
        fitted,
        residuals,
        float(r_squared),
        float(adjusted),
        float(np.sqrt(sigma2)),
        covariance,
        df,
        design,
        y,
        add_intercept,
        names,
    )


def sequential_sums_of_squares(
    predictors: ArrayLike,
    response: ArrayLike,
    *,
    feature_names: Sequence[str] | None = None,
    add_intercept: bool = True,
) -> pd.Series:
    """Additional regression sum of squares contributed by predictors in order."""

    X = np.asarray(predictors, dtype=float)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    y = np.asarray(response, dtype=float).reshape(-1)
    names = tuple(feature_names) if feature_names is not None else tuple(f"x{index}" for index in range(X.shape[1]))
    baseline = np.sum((y - y.mean()) ** 2) if add_intercept else float(y @ y)
    previous_rss = float(baseline)
    contributions: list[float] = []
    for width in range(1, X.shape[1] + 1):
        model = fit_linear_regression(X[:, :width], y, add_intercept=add_intercept, feature_names=names[:width])
        rss = float(model.residuals @ model.residuals)
        contributions.append(previous_rss - rss)
        previous_rss = rss
    return pd.Series(contributions, index=names, name="sequential_sum_of_squares")
