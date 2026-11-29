"""Linear-programming models with named decisions and sensitivity output."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import linprog

from .._utils import as_1d, validate_names
from ..exceptions import InfeasibleModelError, ValidationError


@dataclass(slots=True)
class LinearProgramResult:
    """Named LP decisions with primal, slack, bound, and dual reports."""

    decisions: pd.Series
    objective: float
    success: bool
    message: str
    inequality_report: pd.DataFrame
    equality_report: pd.DataFrame
    bound_report: pd.DataFrame
    raw: Any = field(default=None, repr=False)


@dataclass(slots=True)
class LinearProgram:
    """Canonical LP model.

    The reported shadow prices are derivatives of the *reported* objective value
    with respect to right-hand sides. This sign convention remains consistent
    for minimization and maximization models.
    """

    objective: ArrayLike
    A_ub: ArrayLike | None = None
    b_ub: ArrayLike | None = None
    A_eq: ArrayLike | None = None
    b_eq: ArrayLike | None = None
    bounds: Sequence[tuple[float | None, float | None]] | None = None
    maximize: bool = False
    variable_names: Sequence[str] | None = None
    inequality_names: Sequence[str] | None = None
    equality_names: Sequence[str] | None = None

    def solve(self, *, method: str = "highs", options: dict | None = None, raise_on_failure: bool = False) -> LinearProgramResult:
        c = as_1d(self.objective, name="objective")
        n = c.size
        variable_names = validate_names(self.variable_names, n, prefix="x")
        A_ub = self._matrix(self.A_ub, n, "A_ub")
        b_ub = self._rhs(self.b_ub, A_ub, "b_ub")
        A_eq = self._matrix(self.A_eq, n, "A_eq")
        b_eq = self._rhs(self.b_eq, A_eq, "b_eq")
        bounds = self.bounds if self.bounds is not None else [(0.0, None)] * n
        if len(bounds) != n:
            raise ValidationError("bounds must have one entry per variable")

        sign = -1.0 if self.maximize else 1.0
        result = linprog(
            sign * c,
            A_ub=A_ub,
            b_ub=b_ub,
            A_eq=A_eq,
            b_eq=b_eq,
            bounds=bounds,
            method=method,
            options=options,
        )
        if raise_on_failure and not result.success:
            if result.status == 2:
                raise InfeasibleModelError(str(result.message))
            raise RuntimeError(str(result.message))

        decisions = pd.Series(
            np.asarray(result.x if result.x is not None else np.full(n, np.nan), dtype=float),
            index=variable_names,
            name="value",
        )
        objective_value = float(c @ decisions.to_numpy()) if result.x is not None else float("nan")
        objective_sign = -1.0 if self.maximize else 1.0

        inequality_names = validate_names(self.inequality_names, 0 if A_ub is None else A_ub.shape[0], prefix="ineq")
        equality_names = validate_names(self.equality_names, 0 if A_eq is None else A_eq.shape[0], prefix="eq")

        inequality_report = self._constraint_report(
            names=inequality_names,
            lhs=None if A_ub is None or result.x is None else A_ub @ result.x,
            rhs=b_ub,
            residual=getattr(getattr(result, "ineqlin", None), "residual", None),
            marginal=getattr(getattr(result, "ineqlin", None), "marginals", None),
            objective_sign=objective_sign,
            sense="<=",
        )
        equality_report = self._constraint_report(
            names=equality_names,
            lhs=None if A_eq is None or result.x is None else A_eq @ result.x,
            rhs=b_eq,
            residual=getattr(getattr(result, "eqlin", None), "residual", None),
            marginal=getattr(getattr(result, "eqlin", None), "marginals", None),
            objective_sign=objective_sign,
            sense="=",
        )
        lower = getattr(result, "lower", None)
        upper = getattr(result, "upper", None)
        bound_report = pd.DataFrame(
            {
                "value": decisions.to_numpy(),
                "lower_residual": np.asarray(getattr(lower, "residual", np.full(n, np.nan))),
                "lower_marginal": objective_sign * np.asarray(getattr(lower, "marginals", np.full(n, np.nan))),
                "upper_residual": np.asarray(getattr(upper, "residual", np.full(n, np.nan))),
                "upper_marginal": objective_sign * np.asarray(getattr(upper, "marginals", np.full(n, np.nan))),
            },
            index=variable_names,
        )
        return LinearProgramResult(
            decisions=decisions,
            objective=objective_value,
            success=bool(result.success),
            message=str(result.message),
            inequality_report=inequality_report,
            equality_report=equality_report,
            bound_report=bound_report,
            raw=result,
        )

    @staticmethod
    def _matrix(value: ArrayLike | None, width: int, name: str) -> NDArray[np.float64] | None:
        if value is None:
            return None
        matrix = np.asarray(value, dtype=float)
        if matrix.ndim == 1:
            matrix = matrix.reshape(1, -1)
        if matrix.ndim != 2 or matrix.shape[1] != width:
            raise ValidationError(f"{name} must have {width} columns")
        return matrix

    @staticmethod
    def _rhs(value: ArrayLike | None, matrix: NDArray[np.float64] | None, name: str) -> NDArray[np.float64] | None:
        if matrix is None:
            if value is not None:
                raise ValidationError(f"{name} was supplied without its coefficient matrix")
            return None
        if value is None:
            raise ValidationError(f"{name} is required")
        rhs = as_1d(value, name=name)
        if rhs.size != matrix.shape[0]:
            raise ValidationError(f"{name} must have one value per row")
        return rhs

    @staticmethod
    def _constraint_report(
        *,
        names: tuple[str, ...],
        lhs: NDArray[np.float64] | None,
        rhs: NDArray[np.float64] | None,
        residual,
        marginal,
        objective_sign: float,
        sense: str,
    ) -> pd.DataFrame:
        if not names:
            return pd.DataFrame(columns=["lhs", "sense", "rhs", "slack", "shadow_price", "binding"])
        lhs_array = np.asarray(lhs, dtype=float)
        rhs_array = np.asarray(rhs, dtype=float)
        slack = np.asarray(residual, dtype=float)
        shadow = objective_sign * np.asarray(marginal, dtype=float)
        return pd.DataFrame(
            {
                "lhs": lhs_array,
                "sense": sense,
                "rhs": rhs_array,
                "slack": slack,
                "shadow_price": shadow,
                "binding": np.isclose(slack, 0.0, atol=1e-8),
            },
            index=names,
        )
