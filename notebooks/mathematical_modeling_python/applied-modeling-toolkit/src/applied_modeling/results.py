"""Shared result objects with predictable conversion helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray


@dataclass(slots=True, frozen=True)
class ConvergenceInfo:
    """Common metadata for iterative numerical methods."""

    converged: bool
    iterations: int
    residual_norm: float
    message: str = ""


@dataclass(slots=True)
class RootResult:
    """Result of a scalar or vector root solver."""

    root: float | NDArray[np.float64]
    residual: float | NDArray[np.float64]
    convergence: ConvergenceInfo
    history: NDArray[np.float64] | None = None


@dataclass(slots=True)
class OptimizationResult:
    """Uniform view of scalar and multivariable optimization output."""

    x: NDArray[np.float64]
    objective: float
    success: bool
    message: str
    iterations: int | None = None
    evaluations: int | None = None
    raw: Any = field(default=None, repr=False)

    def to_series(self, names: tuple[str, ...] | list[str] | None = None) -> pd.Series:
        if names is None:
            names = [f"x{index}" for index in range(self.x.size)]
        return pd.Series(self.x, index=list(names), name="decision")


@dataclass(slots=True)
class SimulationResult:
    """Time-indexed simulation result.

    ``states`` is always stored as ``(n_observations, n_state_variables)``.
    """

    time: NDArray[np.float64]
    states: NDArray[np.float64]
    state_names: tuple[str, ...]
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_frame(self) -> pd.DataFrame:
        frame = pd.DataFrame(self.states, columns=self.state_names, index=self.time)
        frame.index.name = "time"
        return frame

    @property
    def final_state(self) -> NDArray[np.float64]:
        return self.states[-1].copy()


@dataclass(slots=True, frozen=True)
class StabilityResult:
    """Local stability classification based on eigenvalues."""

    classification: str
    stable: bool | None
    eigenvalues: NDArray[np.complex128]
    criterion_value: float
    message: str


@dataclass(slots=True, frozen=True)
class MonteCarloResult:
    """Estimate and uncertainty from independent Monte Carlo replications."""

    estimate: float
    standard_error: float
    confidence_interval: tuple[float, float]
    variance: float
    samples: int
    confidence: float
    metadata: dict[str, Any] = field(default_factory=dict)
