"""Mixed-integer programming and a compact branch-and-bound implementation."""

from __future__ import annotations

from dataclasses import dataclass, field
import heapq
from typing import Any, Sequence

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import Bounds, LinearConstraint, linprog, milp

from .._utils import as_1d, validate_names
from ..exceptions import InfeasibleModelError, ValidationError


@dataclass(slots=True)
class IntegerProgramResult:
    """Named mixed-integer decisions and solver termination metadata."""

    decisions: pd.Series
    objective: float
    success: bool
    message: str
    nodes_explored: int | None = None
    mip_gap: float | None = None
    raw: Any = field(default=None, repr=False)


@dataclass(slots=True)
class MixedIntegerProgram:
    """Thin, named model around :func:`scipy.optimize.milp`."""

    objective: ArrayLike
    A: ArrayLike | None = None
    lower_constraints: ArrayLike | None = None
    upper_constraints: ArrayLike | None = None
    lower_bounds: ArrayLike | float = 0.0
    upper_bounds: ArrayLike | float = np.inf
    integrality: ArrayLike | int = 1
    maximize: bool = False
    variable_names: Sequence[str] | None = None

    def solve(self, *, options: dict | None = None, raise_on_failure: bool = False) -> IntegerProgramResult:
        c = as_1d(self.objective, name="objective")
        n = c.size
        names = validate_names(self.variable_names, n, prefix="x")
        lower_bounds = np.broadcast_to(np.asarray(self.lower_bounds, dtype=float), (n,)).copy()
        upper_bounds = np.broadcast_to(np.asarray(self.upper_bounds, dtype=float), (n,)).copy()
        integrality = np.broadcast_to(np.asarray(self.integrality, dtype=int), (n,)).copy()
        if np.any(lower_bounds > upper_bounds):
            raise ValidationError("lower_bounds must not exceed upper_bounds")
        constraints = None
        if self.A is not None:
            A = np.asarray(self.A, dtype=float)
            if A.ndim == 1:
                A = A.reshape(1, -1)
            if A.shape[1] != n:
                raise ValidationError("A has the wrong number of columns")
            if self.lower_constraints is None or self.upper_constraints is None:
                raise ValidationError("both lower_constraints and upper_constraints are required")
            lb = np.broadcast_to(np.asarray(self.lower_constraints, dtype=float), (A.shape[0],)).copy()
            ub = np.broadcast_to(np.asarray(self.upper_constraints, dtype=float), (A.shape[0],)).copy()
            constraints = LinearConstraint(A, lb, ub)

        sign = -1.0 if self.maximize else 1.0
        result = milp(
            sign * c,
            integrality=integrality,
            bounds=Bounds(lower_bounds, upper_bounds),
            constraints=constraints,
            options=options,
        )
        if raise_on_failure and not result.success:
            if result.status == 2:
                raise InfeasibleModelError(str(result.message))
            raise RuntimeError(str(result.message))
        x = np.asarray(result.x if result.x is not None else np.full(n, np.nan), dtype=float)
        return IntegerProgramResult(
            decisions=pd.Series(x, index=names, name="value"),
            objective=float(c @ x) if result.x is not None else float("nan"),
            success=bool(result.success),
            message=str(result.message),
            nodes_explored=int(getattr(result, "mip_node_count", 0)),
            mip_gap=float(getattr(result, "mip_gap", np.nan)),
            raw=result,
        )


@dataclass(order=True, slots=True)
class _Node:
    priority: float
    serial: int
    bounds: tuple[tuple[float | None, float | None], ...] = field(compare=False)


def branch_and_bound(
    objective: ArrayLike,
    *,
    A_ub: ArrayLike | None = None,
    b_ub: ArrayLike | None = None,
    A_eq: ArrayLike | None = None,
    b_eq: ArrayLike | None = None,
    bounds: Sequence[tuple[float | None, float | None]] | None = None,
    integer_indices: Sequence[int] | None = None,
    maximize: bool = False,
    variable_names: Sequence[str] | None = None,
    integrality_tolerance: float = 1e-8,
    node_limit: int = 10_000,
) -> IntegerProgramResult:
    """Educational branch-and-bound solver using LP relaxations.

    This routine is intentionally compact and suitable for small models. Use
    :class:`MixedIntegerProgram` for larger or production models.
    """

    c = as_1d(objective, name="objective")
    n = c.size
    names = validate_names(variable_names, n, prefix="x")
    integer_set = set(range(n) if integer_indices is None else map(int, integer_indices))
    if any(index < 0 or index >= n for index in integer_set):
        raise ValidationError("integer_indices contains an invalid index")
    if node_limit < 1:
        raise ValidationError("node_limit must be positive")
    base_bounds = tuple(bounds if bounds is not None else [(0.0, None)] * n)
    if len(base_bounds) != n:
        raise ValidationError("bounds must have one entry per variable")

    sign = -1.0 if maximize else 1.0
    incumbent_x: NDArray[np.float64] | None = None
    incumbent_transformed = np.inf
    queue: list[_Node] = [_Node(priority=-np.inf, serial=0, bounds=base_bounds)]
    serial = 1
    explored = 0

    while queue and explored < node_limit:
        node = heapq.heappop(queue)
        relaxation = linprog(
            sign * c,
            A_ub=A_ub,
            b_ub=b_ub,
            A_eq=A_eq,
            b_eq=b_eq,
            bounds=node.bounds,
            method="highs",
        )
        explored += 1
        if not relaxation.success:
            continue
        bound_value = float(relaxation.fun)
        if incumbent_x is not None and bound_value >= incumbent_transformed - 1e-12:
            continue
        x = np.asarray(relaxation.x, dtype=float)
        fractional_index = next(
            (
                index
                for index in integer_set
                if abs(x[index] - round(x[index])) > integrality_tolerance
            ),
            None,
        )
        if fractional_index is None:
            incumbent_x = x.copy()
            incumbent_transformed = bound_value
            continue

        value = x[fractional_index]
        floor_value = float(np.floor(value))
        ceil_value = float(np.ceil(value))
        current_lower, current_upper = node.bounds[fractional_index]

        left_bounds = list(node.bounds)
        new_upper = floor_value if current_upper is None else min(float(current_upper), floor_value)
        if current_lower is None or float(current_lower) <= new_upper:
            left_bounds[fractional_index] = (current_lower, new_upper)
            heapq.heappush(queue, _Node(bound_value, serial, tuple(left_bounds)))
            serial += 1

        right_bounds = list(node.bounds)
        new_lower = ceil_value if current_lower is None else max(float(current_lower), ceil_value)
        if current_upper is None or new_lower <= float(current_upper):
            right_bounds[fractional_index] = (new_lower, current_upper)
            heapq.heappush(queue, _Node(bound_value, serial, tuple(right_bounds)))
            serial += 1

    if incumbent_x is None:
        message = "no integer feasible solution found"
        return IntegerProgramResult(
            pd.Series(np.full(n, np.nan), index=names, name="value"),
            float("nan"),
            False,
            message,
            nodes_explored=explored,
        )
    message = "optimal integer solution found" if not queue else "node limit reached; returning incumbent"
    return IntegerProgramResult(
        decisions=pd.Series(incumbent_x, index=names, name="value"),
        objective=float(c @ incumbent_x),
        success=not queue,
        message=message,
        nodes_explored=explored,
    )
