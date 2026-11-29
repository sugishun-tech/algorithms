"""Transportation and assignment models built on the LP/MILP primitives."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from .._utils import as_1d, validate_names
from ..exceptions import ValidationError
from .integer import MixedIntegerProgram
from .linear import LinearProgram


@dataclass(slots=True)
class TransportationResult:
    """Optimal shipment table with source and destination utilization."""

    shipments: pd.DataFrame
    objective: float
    success: bool
    message: str
    source_report: pd.DataFrame
    destination_report: pd.DataFrame


@dataclass(slots=True)
class TransportationProblem:
    """Balanced-demand transportation model solved as an LP or MILP."""

    costs: ArrayLike
    supply: ArrayLike
    demand: ArrayLike
    source_names: Sequence[str] | None = None
    destination_names: Sequence[str] | None = None
    integral: bool = False

    def solve(self) -> TransportationResult:
        costs = np.asarray(self.costs, dtype=float)
        if costs.ndim != 2 or not np.all(np.isfinite(costs)):
            raise ValidationError("costs must be a finite two-dimensional matrix")
        supply = as_1d(self.supply, name="supply")
        demand = as_1d(self.demand, name="demand")
        sources, destinations = costs.shape
        if supply.size != sources or demand.size != destinations:
            raise ValidationError("cost matrix shape must match supply and demand")
        if np.any(supply < 0) or np.any(demand < 0):
            raise ValidationError("supply and demand must be nonnegative")
        if supply.sum() + 1e-9 < demand.sum():
            raise ValidationError("total supply is smaller than total demand")

        source_names = validate_names(self.source_names, sources, prefix="source")
        destination_names = validate_names(self.destination_names, destinations, prefix="destination")
        n = sources * destinations
        A_rows: list[np.ndarray] = []
        lower: list[float] = []
        upper: list[float] = []
        constraint_names: list[str] = []

        for i in range(sources):
            row = np.zeros(n)
            row[i * destinations : (i + 1) * destinations] = 1.0
            A_rows.append(row)
            lower.append(-np.inf)
            upper.append(float(supply[i]))
            constraint_names.append(f"supply:{source_names[i]}")
        for j in range(destinations):
            row = np.zeros(n)
            row[j::destinations] = 1.0
            A_rows.append(row)
            lower.append(float(demand[j]))
            upper.append(float(demand[j]))
            constraint_names.append(f"demand:{destination_names[j]}")

        variable_names = [f"{source}->{destination}" for source in source_names for destination in destination_names]
        A = np.vstack(A_rows)
        c = costs.ravel()
        if self.integral:
            result = MixedIntegerProgram(
                c,
                A=A,
                lower_constraints=lower,
                upper_constraints=upper,
                lower_bounds=0.0,
                upper_bounds=np.inf,
                integrality=1,
                variable_names=variable_names,
            ).solve()
            vector = result.decisions.to_numpy()
            source_values = vector.reshape(sources, destinations).sum(axis=1)
            destination_values = vector.reshape(sources, destinations).sum(axis=0)
            message = result.message
            success = result.success
            objective = result.objective
        else:
            A_ub = A[:sources]
            b_ub = supply
            A_eq = A[sources:]
            b_eq = demand
            result = LinearProgram(
                c,
                A_ub=A_ub,
                b_ub=b_ub,
                A_eq=A_eq,
                b_eq=b_eq,
                variable_names=variable_names,
                inequality_names=constraint_names[:sources],
                equality_names=constraint_names[sources:],
            ).solve()
            vector = result.decisions.to_numpy()
            source_values = vector.reshape(sources, destinations).sum(axis=1)
            destination_values = vector.reshape(sources, destinations).sum(axis=0)
            message = result.message
            success = result.success
            objective = result.objective

        shipments = pd.DataFrame(vector.reshape(sources, destinations), index=source_names, columns=destination_names)
        source_report = pd.DataFrame(
            {"shipped": source_values, "available": supply, "unused": supply - source_values},
            index=source_names,
        )
        destination_report = pd.DataFrame(
            {"received": destination_values, "required": demand, "surplus": destination_values - demand},
            index=destination_names,
        )
        return TransportationResult(shipments, objective, success, message, source_report, destination_report)
