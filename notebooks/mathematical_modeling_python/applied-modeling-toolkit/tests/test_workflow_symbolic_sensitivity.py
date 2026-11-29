import numpy as np
import pytest
import sympy as sp

from applied_modeling import Assumption, FiveStepStudy, Variable
from applied_modeling.sensitivity import (
    decision_regret,
    local_sensitivity,
    parameter_sweep,
    robustness_envelope,
    sensitivity_matrix,
)
from applied_modeling.symbolic import critical_points, gradient, hessian, relative_sensitivity, solve_lagrange


def test_five_step_study_round_trip():
    study = FiveStepStudy(
        question="Where is the minimum?",
        variables=[Variable("x", "m", "decision")],
        assumptions=[Assumption("Quadratic objective")],
        objective="minimize cost",
    )
    study.select("one-variable optimization").formulate(lambda x: (x - 2) ** 2)
    study.solve(lambda f: 2.0).conclude(lambda result: f"Choose x={result:g}.")
    study.validate(complete=True)
    report = study.to_markdown()
    assert "Choose x=2" in report
    assert "one-variable optimization" in report


def test_symbolic_gradient_hessian_and_critical_point():
    x, y = sp.symbols("x y")
    f = (x - 1) ** 2 + 2 * (y + 3) ** 2
    assert gradient(f, [x, y]) == sp.Matrix([2 * x - 2, 4 * y + 12])
    assert hessian(f, [x, y]) == sp.Matrix([[2, 0], [0, 4]])
    assert critical_points(f, [x, y]) == [{x: 1, y: -3}]


def test_symbolic_lagrange_solution_and_relative_sensitivity():
    x, y, p = sp.symbols("x y p", positive=True)
    solutions = solve_lagrange(x + 2 * y, [x, y], [x**2 + y**2], [1])
    points = {(sp.simplify(item[x]), sp.simplify(item[y])) for item in solutions}
    assert (sp.sqrt(5) / 5, 2 * sp.sqrt(5) / 5) in points
    assert sp.simplify(relative_sensitivity(p**3, p) - 3) == 0


def test_local_sensitivity_and_matrix():
    def model(a, b):
        return np.array([a * b, a**2])

    result = local_sensitivity(model, {"a": 2.0, "b": 3.0}, "a")
    assert np.allclose(result.derivative, [3.0, 4.0], rtol=1e-5)
    assert np.allclose(result.elasticity, [1.0, 2.0], rtol=1e-5)
    matrix = sensitivity_matrix(model, {"a": 2.0, "b": 3.0})
    assert np.allclose(matrix.loc["y0", ["a", "b"]], [1.0, 1.0], rtol=1e-5)


def test_parameter_sweep_and_robustness_envelope():
    frame = parameter_sweep(lambda a, b: [a + b, a * b], {"a": [1, 2], "b": [3, 4]}, output_names=["sum", "product"])
    assert frame.shape == (4, 4)
    assert set(frame["product"]) == {3.0, 4.0, 6.0, 8.0}
    envelope = robustness_envelope(frame[["sum", "product"]].to_numpy(), output_names=["sum", "product"])
    assert np.allclose(envelope.loc["sum", ["minimum", "maximum"]], [4, 6])
    assert np.allclose(envelope.loc["product", ["minimum", "maximum"]], [3, 8])


def test_decision_regret():
    objective = lambda decision, params: -(float(np.asarray(decision)[0]) - params["target"]) ** 2
    regret = decision_regret(objective, [0.0], [2.0], {"target": 2.0}, maximize=True)
    assert regret == 4.0


def test_robustness_envelope_handles_single_1d_observation() -> None:
    frame = robustness_envelope([3.5])
    assert frame.loc[0, "mean"] == pytest.approx(3.5)
    assert frame.loc[0, "std"] == pytest.approx(0.0)
