# API overview

## Top level

- `FiveStepStudy`, `Variable`, `Assumption`
- `local_sensitivity`, `sensitivity_matrix`, `parameter_sweep`
- 共通result: `OptimizationResult`, `SimulationResult`, `StabilityResult`, `MonteCarloResult`

## `applied_modeling.optimization`

- Roots: `newton_scalar`, `newton_system`
- Scalar: `optimize_scalar`, `global_scalar_optimize`
- Multivariable: `random_search`, `optimize`, `global_then_local`
- LP: `LinearProgram`
- MILP: `MixedIntegerProgram`, `branch_and_bound`
- Network-like model: `TransportationProblem`

## `applied_modeling.dynamics`

- Systems: `ContinuousSystem`, `DiscreteSystem`
- Integration: `euler`, `rk4`, `solve_ode`, `simulate_discrete`
- Stability: `continuous_stability`, `discrete_stability`, `classify_linear_2d`
- Phase data: `vector_field_grid`, `nullcline_values`
- Chaos: `iterate_map`, `bifurcation_data`, `lyapunov_exponent_map`, `box_counting_dimension`

## `applied_modeling.probability`

- `DiscreteDistribution`
- `conditional_probability`, `bayes_update`
- `inverse_transform_sample`, `exponential_waiting_times`, `poisson_arrival_times`
- `mean_confidence_interval`, `proportion_confidence_interval`, `bootstrap_interval`
- `clt_experiment`, `strong_law_path`

## `applied_modeling.stochastic`

- `MarkovChain`, `ContinuousTimeMarkovChain`
- `fit_linear_regression`, `sequential_sums_of_squares`
- `autocorrelation`, `fit_ar`, `select_ar_order`, `change_point_sse`

## `applied_modeling.simulation`

- `monte_carlo_estimate`, `estimate_probability`, `simulate_until_precision`
- `antithetic_uniform_estimate`, `control_variate_estimate`, `common_random_numbers_difference`
- `first_passage_time`, `first_passage_replications`
- `propagate_distribution`, `event_probability_by_absorption`, `finite_horizon_expected_reward`

## `applied_modeling.pde`

- Classical: `gaussian_point_source`, `explicit_advection_diffusion_1d`, `fourier_advection_diffusion_periodic`, `particle_tracking`
- Fractional: `grunwald_letnikov_weights`, `grunwald_letnikov_derivative`, `fractional_laplacian_periodic`, `fractional_diffusion_periodic`, `stable_levy_motion`, `fractional_particle_tracking`

詳細な引数と返り値は各関数のdocstringを参照してください。
