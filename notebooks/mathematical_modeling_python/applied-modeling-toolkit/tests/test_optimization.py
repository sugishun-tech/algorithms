import numpy as np

from applied_modeling.optimization import (
    LinearProgram,
    MixedIntegerProgram,
    TransportationProblem,
    branch_and_bound,
    classify_stationary_point,
    global_scalar_optimize,
    global_then_local,
    newton_scalar,
    newton_system,
    optimize_scalar,
    random_search,
)


def test_newton_scalar():
    result = newton_scalar(lambda x: x**2 - 2, lambda x: 2 * x, 1.0)
    assert result.convergence.converged
    assert abs(result.root - np.sqrt(2)) < 1e-10


def test_newton_system():
    result = newton_system(lambda x: [x[0] ** 2 + x[1] ** 2 - 1, x[0] - x[1]], [0.8, 0.6])
    assert result.convergence.converged
    assert np.allclose(result.root, [np.sqrt(0.5), np.sqrt(0.5)], atol=1e-9)


def test_scalar_optimization_min_and_max():
    minimum = optimize_scalar(lambda x: (x - 4) ** 2 + 3, bounds=(-10, 10))
    maximum = global_scalar_optimize(lambda x: -(x - 1.5) ** 2 + 7, (-5, 5), maximize=True)
    assert minimum.success and abs(minimum.x[0] - 4) < 1e-6
    assert maximum.success and abs(maximum.x[0] - 1.5) < 1e-6
    assert abs(maximum.objective - 7) < 1e-8


def test_random_and_global_then_local():
    objective = lambda x: (x[0] - 1) ** 2 + (x[1] + 2) ** 2
    coarse = random_search(objective, [(-5, 5), (-5, 5)], samples=5000, seed=1)
    refined = global_then_local(objective, [(-5, 5), (-5, 5)], global_samples=500, seed=1)
    assert coarse.objective < 0.05
    assert refined.success
    assert np.allclose(refined.x, [1, -2], atol=1e-5)


def test_stationary_point_classification():
    assert classify_stationary_point([[2, 0], [0, 1]]).classification == "strict_local_minimum"
    assert classify_stationary_point([[-2, 0], [0, -1]]).classification == "strict_local_maximum"
    assert classify_stationary_point([[1, 0], [0, -1]]).classification == "saddle"


def test_linear_program_and_shadow_prices():
    # max 3x + 2y subject to x+y<=4, x<=2, y<=3
    model = LinearProgram(
        [3, 2],
        A_ub=[[1, 1], [1, 0], [0, 1]],
        b_ub=[4, 2, 3],
        maximize=True,
        variable_names=["x", "y"],
        inequality_names=["capacity", "x_cap", "y_cap"],
    )
    result = model.solve()
    assert result.success
    assert np.allclose(result.decisions[["x", "y"]], [2, 2])
    assert np.isclose(result.objective, 10)
    assert result.inequality_report.loc["capacity", "binding"]
    assert result.inequality_report.loc["capacity", "shadow_price"] > 0


def test_mixed_integer_program():
    # max 5x + 4y, 6x+4y<=24, x+2y<=6, integer
    model = MixedIntegerProgram(
        [5, 4],
        A=[[6, 4], [1, 2]],
        lower_constraints=[-np.inf, -np.inf],
        upper_constraints=[24, 6],
        integrality=[1, 1],
        maximize=True,
        variable_names=["x", "y"],
    )
    result = model.solve()
    assert result.success
    assert np.isclose(result.objective, 20)
    assert np.allclose(result.decisions, np.round(result.decisions))


def test_branch_and_bound_matches_milp():
    kwargs = dict(
        objective=[5, 4],
        A_ub=[[6, 4], [1, 2]],
        b_ub=[24, 6],
        maximize=True,
        variable_names=["x", "y"],
    )
    result = branch_and_bound(**kwargs)
    assert result.success
    assert np.isclose(result.objective, 20)
    assert np.allclose(result.decisions, np.round(result.decisions))


def test_transportation_problem():
    problem = TransportationProblem(
        costs=[[2, 4], [3, 1]],
        supply=[5, 5],
        demand=[4, 6],
        source_names=["A", "B"],
        destination_names=["X", "Y"],
    )
    result = problem.solve()
    assert result.success
    assert np.isclose(result.shipments.values.sum(), 10)
    assert np.allclose(result.destination_report["received"], [4, 6])
    assert np.isclose(result.objective, 17)
