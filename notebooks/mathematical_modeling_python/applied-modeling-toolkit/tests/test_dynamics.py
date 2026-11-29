import numpy as np

from applied_modeling.dynamics import (
    ContinuousSystem,
    DiscreteSystem,
    bifurcation_data,
    box_counting_dimension,
    classify_linear_2d,
    continuous_linear_trajectory,
    continuous_stability,
    convergence_study,
    discrete_stability,
    euler,
    iterate_map,
    lyapunov_exponent_map,
    rk4,
    trajectory_separation,
    vector_field_grid,
)


def test_euler_and_rk4_convergence():
    rhs = lambda t, x: -x
    exact = np.exp(-1)
    euler_result = euler(rhs, [1], (0, 1), steps=100, state_names=["x"])
    rk4_result = rk4(rhs, [1], (0, 1), steps=10, state_names=["x"])
    assert abs(euler_result.final_state[0] - exact) < 0.003
    assert abs(rk4_result.final_state[0] - exact) < 1e-6
    table = convergence_study(euler, rhs, [1], (0, 1), [10, 20, 40], reference=[exact])
    assert table.iloc[-1]["error"] < table.iloc[0]["error"]


def test_continuous_system_equilibrium_and_stability():
    system = ContinuousSystem(lambda t, x: np.array([x[0] * (1 - x[0])]), 1, state_names=["population"])
    equilibrium = system.equilibrium([0.8])
    assert equilibrium.success
    assert np.allclose(equilibrium.point, [1.0], atol=1e-8)
    assert equilibrium.stability.stable is True
    simulation = system.simulate([0.1], (0, 20), t_eval=np.linspace(0, 20, 101))
    assert simulation.final_state[0] > 0.99


def test_discrete_system_stability():
    stable = DiscreteSystem(lambda x: 0.5 * x, 1)
    unstable = DiscreteSystem(lambda x: 1.2 * x, 1)
    assert stable.equilibrium([0.1]).stability.stable is True
    assert unstable.equilibrium([0.1]).stability.stable is False
    assert stable.simulate([1], steps=10).final_state[0] < 0.001


def test_eigenvalue_classifiers_and_linear_trajectory():
    assert continuous_stability([[-1, 0], [0, -2]]).stable is True
    assert discrete_stability([[0.5, 0], [0, -0.8]]).stable is True
    assert classify_linear_2d([[0, -1], [1, -0.2]]) == "spiral_sink"
    trajectory = continuous_linear_trajectory([[-1]], [1], [0, 1])
    assert np.allclose(trajectory[:, 0], [1, np.exp(-1)])


def test_vector_field_grid():
    grid = vector_field_grid(lambda x: [-x[0], -2 * x[1]], (-1, 1), (-1, 1), density=5, normalize=True)
    assert grid.x.shape == (5, 5)
    center = (2, 2)
    assert grid.u[center] == 0 and grid.v[center] == 0


def test_iterated_map_lyapunov_and_bifurcation():
    logistic = lambda r: lambda x: r * x * (1 - x)
    values = iterate_map(logistic(3.2), 0.2, steps=20, burn_in=100)
    assert np.all((0 <= values) & (values <= 1))
    exponent = lyapunov_exponent_map(logistic(4.0), lambda x: 4 * (1 - 2 * x), 0.123, steps=5000, burn_in=500)
    assert exponent > 0.5
    frame = bifurcation_data(logistic, [2.5, 3.5], initial=0.2, burn_in=100, keep=10)
    assert frame.shape == (20, 2)


def test_trajectory_separation_and_box_dimension():
    mapping = lambda x: np.array([4 * x[0] * (1 - x[0])])
    distances = trajectory_separation(mapping, [0.2], [1e-10], steps=30)
    assert distances.max() > distances[0] * 1000
    t = np.linspace(0, 1, 5000)
    line = np.column_stack([t, t])
    result = box_counting_dimension(line, box_sizes=2.0 ** -np.arange(2, 8))
    assert 0.9 < result.dimension < 1.1
