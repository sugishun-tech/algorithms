"""Small SymPy layer for recurring modeling operations."""

from __future__ import annotations

from collections.abc import Sequence

import sympy as sp


def gradient(expression: sp.Expr, variables: Sequence[sp.Symbol]) -> sp.Matrix:
    """Return the symbolic gradient as a column matrix."""

    return sp.Matrix([sp.diff(expression, variable) for variable in variables])


def hessian(expression: sp.Expr, variables: Sequence[sp.Symbol]) -> sp.Matrix:
    """Return the symbolic Hessian matrix."""

    return sp.hessian(expression, variables)


def jacobian(expressions: Sequence[sp.Expr], variables: Sequence[sp.Symbol]) -> sp.Matrix:
    """Return the Jacobian of a vector-valued symbolic expression."""

    return sp.Matrix(expressions).jacobian(variables)


def critical_points(expression: sp.Expr, variables: Sequence[sp.Symbol]) -> list[dict[sp.Symbol, sp.Expr]]:
    """Solve the first-order stationarity equations symbolically."""

    equations = [sp.Eq(sp.diff(expression, variable), 0) for variable in variables]
    solutions = sp.solve(equations, list(variables), dict=True)
    return list(solutions)


def lagrange_system(
    objective: sp.Expr,
    variables: Sequence[sp.Symbol],
    constraints: Sequence[sp.Expr],
    values: Sequence[sp.Expr] | None = None,
) -> tuple[sp.Expr, tuple[sp.Symbol, ...], list[sp.Expr]]:
    """Construct a Lagrangian and its stationarity equations.

    Constraints are interpreted as ``constraint == value``. When ``values`` is
    omitted, every constraint is interpreted as equal to zero.
    """

    if values is None:
        values = [sp.Integer(0)] * len(constraints)
    if len(values) != len(constraints):
        raise ValueError("values and constraints must have the same length")
    multipliers = tuple(sp.Symbol(f"lambda_{index}") for index in range(len(constraints)))
    lagrangian = objective - sum(
        multiplier * (constraint - value)
        for multiplier, constraint, value in zip(multipliers, constraints, values, strict=True)
    )
    equations = [sp.diff(lagrangian, variable) for variable in variables]
    equations.extend(constraint - value for constraint, value in zip(constraints, values, strict=True))
    return sp.expand(lagrangian), multipliers, equations


def solve_lagrange(
    objective: sp.Expr,
    variables: Sequence[sp.Symbol],
    constraints: Sequence[sp.Expr],
    values: Sequence[sp.Expr] | None = None,
) -> list[dict[sp.Symbol, sp.Expr]]:
    """Solve the Lagrange multiplier equations symbolically."""

    _, multipliers, equations = lagrange_system(objective, variables, constraints, values)
    unknowns = [*variables, *multipliers]
    return list(sp.solve(equations, unknowns, dict=True))


def relative_sensitivity(output: sp.Expr, parameter: sp.Symbol) -> sp.Expr:
    """Return the dimensionless local sensitivity ``(d output/d p) * p/output``."""

    return sp.simplify(sp.diff(output, parameter) * parameter / output)


def lambdify(expression: sp.Expr | sp.Matrix, variables: Sequence[sp.Symbol]):
    """Create a NumPy-aware numerical function from a symbolic expression."""

    return sp.lambdify(tuple(variables), expression, modules="numpy")
