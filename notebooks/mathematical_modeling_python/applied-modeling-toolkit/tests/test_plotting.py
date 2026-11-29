import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from applied_modeling.dynamics import vector_field_grid
from applied_modeling.plotting import (
    plot_bifurcation,
    plot_particle_histogram,
    plot_phase_trajectory,
    plot_sensitivity,
    plot_simulation,
    plot_transition_matrix,
    plot_vector_field,
)
from applied_modeling.results import SimulationResult


def test_all_plotting_helpers_return_axes() -> None:
    simulation = SimulationResult(
        time=np.linspace(0, 1, 5),
        states=np.column_stack([np.linspace(0, 1, 5), np.linspace(1, 0, 5)]),
        state_names=("x", "y"),
    )
    grid = vector_field_grid(lambda state: [-state[0], -state[1]], (-1, 1), (-1, 1), density=5)
    bifurcation = pd.DataFrame({"parameter": [2.0, 2.5, 3.0], "state": [0.5, 0.6, 0.7]})
    sensitivity = pd.DataFrame({"rate": [0.8, 1.0, 1.2], "response": [2.0, 2.5, 3.1]})

    axes = [
        plot_simulation(simulation),
        plot_phase_trajectory(simulation, "x", "y"),
        plot_vector_field(grid),
        plot_bifurcation(bifurcation),
        plot_sensitivity(sensitivity, "rate", "response"),
        plot_transition_matrix([[0.8, 0.2], [0.1, 0.9]], labels=["a", "b"]),
        plot_particle_histogram(np.linspace(-1, 1, 100)),
    ]

    assert all(axis.figure is not None for axis in axes)
    plt.close("all")
