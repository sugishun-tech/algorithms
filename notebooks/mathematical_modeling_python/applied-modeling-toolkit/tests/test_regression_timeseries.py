import numpy as np

from applied_modeling.stochastic import (
    autocorrelation,
    change_point_sse,
    fit_ar,
    fit_linear_regression,
    linear_detrend,
    select_ar_order,
    sequential_sums_of_squares,
)


def test_linear_regression_coefficients_and_prediction():
    x = np.arange(30, dtype=float)
    y = 2 + 3 * x
    model = fit_linear_regression(x, y, feature_names=["x"])
    assert np.allclose(model.coefficients, [2, 3], atol=1e-10)
    assert model.r_squared == 1
    prediction = model.predict([[40]], interval="prediction")
    assert np.isclose(prediction.loc[0, "prediction"], 122)


def test_regression_diagnostics_and_sequential_sums():
    rng = np.random.default_rng(6)
    x1 = rng.normal(size=100)
    x2 = rng.normal(size=100)
    y = 1 + 2 * x1 + 0.1 * rng.normal(size=100)
    X = np.column_stack([x1, x2])
    model = fit_linear_regression(X, y, feature_names=["x1", "x2"])
    assert model.standardized_residuals.shape == (100,)
    assert model.cooks_distance.shape == (100,)
    sequential = sequential_sums_of_squares(X, y, feature_names=["x1", "x2"])
    assert sequential["x1"] > sequential["x2"] * 100


def test_autocorrelation_and_ar_fit():
    rng = np.random.default_rng(7)
    values = np.empty(600)
    values[0] = 0
    for i in range(1, values.size):
        values[i] = 0.75 * values[i - 1] + rng.normal(scale=0.5)
    acf = autocorrelation(values, max_lag=3)
    assert acf[0] == 1
    assert 0.65 < acf[1] < 0.85
    model = fit_ar(values, 1, include_trend=False)
    assert abs(model.regression.coefficients["lag1"] - 0.75) < 0.07
    forecast = model.forecast(5, simulations=500, seed=7)
    assert forecast.shape == (5, 3)


def test_ar_order_selection_and_detrending():
    rng = np.random.default_rng(8)
    values = np.empty(500)
    values[:2] = 0
    for i in range(2, values.size):
        values[i] = 0.7 * values[i - 1] - 0.4 * values[i - 2] + rng.normal(scale=0.2)
    table = select_ar_order(values, 4, include_trend=False, criterion="bic")
    assert table["selected"].sum() == 1
    assert table.index[table["selected"]][0] in {2, 3}
    residuals, trend = linear_detrend(5 + 0.2 * np.arange(100) + rng.normal(scale=0.1, size=100))
    assert abs(trend.coefficients["time"] - 0.2) < 0.01
    assert abs(residuals.mean()) < 1e-10


def test_change_point_scan():
    x = np.arange(100, dtype=float)
    y = np.where(x < 50, x, 50 + 3 * (x - 50))
    table = change_point_sse(y, min_segment=10)
    best = int(table.index[table["best"]][0])
    assert abs(best - 50) <= 1
