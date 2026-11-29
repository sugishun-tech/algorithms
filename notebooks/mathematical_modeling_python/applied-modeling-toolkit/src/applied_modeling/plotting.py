"""Matplotlib helpers that consume package result objects and return ``Axes``."""

from __future__ import annotations

from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from numpy.typing import ArrayLike

from .dynamics.phase import VectorFieldGrid
from .exceptions import ValidationError
from .results import SimulationResult


def _axes(ax: Axes | None) -> Axes:
    return ax if ax is not None else plt.subplots()[1]


def plot_simulation(result: SimulationResult, *, ax: Axes | None = None, states: Sequence[str] | None = None) -> Axes:
    """Plot selected state variables against time."""

    axis = _axes(ax)
    frame = result.to_frame()
    selected = list(states) if states is not None else list(frame.columns)
    frame[selected].plot(ax=axis)
    axis.set_xlabel("time")
    axis.set_ylabel("state")
    return axis


def plot_phase_trajectory(
    result: SimulationResult,
    x_state: str,
    y_state: str,
    *,
    ax: Axes | None = None,
) -> Axes:
    """Plot one simulated state against another as a phase trajectory."""

    axis = _axes(ax)
    frame = result.to_frame()
    axis.plot(frame[x_state], frame[y_state])
    axis.set_xlabel(x_state)
    axis.set_ylabel(y_state)
    return axis


def plot_vector_field(grid: VectorFieldGrid, *, ax: Axes | None = None) -> Axes:
    """Draw a two-dimensional vector-field grid with ``Axes.quiver``."""

    axis = _axes(ax)
    axis.quiver(grid.x, grid.y, grid.u, grid.v)
    axis.set_xlabel("x")
    axis.set_ylabel("y")
    return axis


def plot_bifurcation(data: pd.DataFrame, *, ax: Axes | None = None, marker_size: float = 0.2) -> Axes:
    """Plot parameter/state pairs produced by :func:`bifurcation_data`."""

    axis = _axes(ax)
    if not {"parameter", "state"}.issubset(data.columns):
        raise ValidationError("data must contain parameter and state columns")
    axis.scatter(data["parameter"], data["state"], s=marker_size)
    axis.set_xlabel("parameter")
    axis.set_ylabel("long-run state")
    return axis


def plot_sensitivity(
    data: pd.DataFrame,
    parameter: str,
    output: str,
    *,
    ax: Axes | None = None,
) -> Axes:
    """Plot one output column against a swept parameter column."""

    axis = _axes(ax)
    axis.plot(data[parameter], data[output], marker="o")
    axis.set_xlabel(parameter)
    axis.set_ylabel(output)
    return axis


def plot_transition_matrix(
    matrix: ArrayLike,
    *,
    labels: Sequence[str] | None = None,
    ax: Axes | None = None,
) -> Axes:
    """Render a square transition matrix as a probability heat map."""

    axis = _axes(ax)
    values = np.asarray(matrix, dtype=float)
    if values.ndim != 2 or values.shape[0] != values.shape[1]:
        raise ValidationError("matrix must be square")
    image = axis.imshow(values, vmin=0, vmax=1)
    axis.figure.colorbar(image, ax=axis, label="probability")
    if labels is not None:
        if len(labels) != values.shape[0]:
            raise ValidationError("labels has the wrong length")
        axis.set_xticks(range(values.shape[0]), labels=labels, rotation=45, ha="right")
        axis.set_yticks(range(values.shape[0]), labels=labels)
    axis.set_xlabel("next state")
    axis.set_ylabel("current state")
    return axis


def plot_particle_histogram(
    positions: ArrayLike,
    *,
    bins: int | Sequence[float] = 50,
    ax: Axes | None = None,
    density: bool = True,
) -> Axes:
    """Plot a histogram of particle positions or other one-dimensional samples."""

    axis = _axes(ax)
    axis.hist(np.asarray(positions, dtype=float).reshape(-1), bins=bins, density=density)
    axis.set_xlabel("position")
    axis.set_ylabel("density" if density else "count")
    return axis
