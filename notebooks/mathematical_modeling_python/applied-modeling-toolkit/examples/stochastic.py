"""Markov chains, OLS, and autoregressive forecasts."""

import numpy as np

from applied_modeling.stochastic import MarkovChain, fit_ar, fit_linear_regression


chain = MarkovChain(
    [[0.8, 0.2], [0.1, 0.9]],
    state_names=["normal", "busy"],
)
stationary = chain.stationary_distribution()
assert np.allclose(stationary, [1 / 3, 2 / 3])

rng = np.random.default_rng(0)
time = np.arange(80.0)
series = 5 + 0.15 * time + rng.normal(scale=0.4, size=time.size)
regression = fit_linear_regression(time, series, feature_names=["time"])
assert regression.r_squared > 0.9

ar_model = fit_ar(series, order=1, include_trend=True)
forecast = ar_model.forecast(steps=5, simulations=1000, seed=0)

print(stationary.to_string())
print(regression.summary_frame().to_string())
print(forecast.to_string())
