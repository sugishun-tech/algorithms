"""Applied Modeling Toolkit.

Reusable scientific-Python primitives for optimization, dynamical systems,
probability, stochastic processes, simulation, and diffusion models.
"""

from . import dynamics, optimization, pde, probability, simulation, stochastic
from .exceptions import (
    AppliedModelingError,
    ConvergenceError,
    InfeasibleModelError,
    ValidationError,
)
from .results import (
    ConvergenceInfo,
    MonteCarloResult,
    OptimizationResult,
    RootResult,
    SimulationResult,
    StabilityResult,
)
from .sensitivity import (
    SensitivityResult,
    decision_regret,
    finite_difference_derivative,
    local_sensitivity,
    parameter_sweep,
    robustness_envelope,
    sensitivity_matrix,
)
from .workflow import Assumption, FiveStepStudy, Variable

__version__ = "0.1.0"

__all__ = [
    "AppliedModelingError",
    "Assumption",
    "ConvergenceError",
    "ConvergenceInfo",
    "FiveStepStudy",
    "InfeasibleModelError",
    "MonteCarloResult",
    "OptimizationResult",
    "RootResult",
    "SensitivityResult",
    "SimulationResult",
    "StabilityResult",
    "ValidationError",
    "Variable",
    "decision_regret",
    "dynamics",
    "finite_difference_derivative",
    "local_sensitivity",
    "optimization",
    "parameter_sweep",
    "pde",
    "probability",
    "robustness_envelope",
    "sensitivity_matrix",
    "simulation",
    "stochastic",
]
