"""Diffusion/advection PDE solvers and stochastic particle tracking."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .._utils import as_1d, get_rng
from ..exceptions import ValidationError


@dataclass(slots=True, frozen=True)
class FieldSolution:
    """Space-time field returned by deterministic PDE solvers."""

    space: NDArray[np.float64]
    time: NDArray[np.float64]
    values: NDArray[np.float64]
    metadata: dict[str, float | str]


@dataclass(slots=True, frozen=True)
class ParticleTrackingResult:
    """Particle locations recorded on a common time grid."""

    time: NDArray[np.float64]
    positions: NDArray[np.float64]
    metadata: dict[str, float | str]

    @property
    def final_positions(self) -> NDArray[np.float64]:
        return self.positions[-1].copy()


def gaussian_point_source(
    space: ArrayLike,
    time: float,
    *,
    variance_rate: float,
    drift: float = 0.0,
    mass: float = 1.0,
    origin: float = 0.0,
) -> NDArray[np.float64]:
    """Point-source solution with mean ``origin + drift*time`` and variance ``D*time``.

    This convention corresponds to ``C_t = -(v C)_x + (D/2) C_xx`` for constant
    drift and variance rate. Naming the parameter ``variance_rate`` avoids the
    traditional factor-of-two ambush.
    """

    x = np.asarray(space, dtype=float)
    time = float(time)
    variance_rate = float(variance_rate)
    if time <= 0 or variance_rate <= 0 or mass < 0:
        raise ValidationError("time and variance_rate must be positive; mass must be nonnegative")
    variance = variance_rate * time
    mean = origin + drift * time
    return mass / np.sqrt(2 * np.pi * variance) * np.exp(-0.5 * (x - mean) ** 2 / variance)


def fick_flux(concentration: ArrayLike, space: ArrayLike, *, diffusivity: float) -> NDArray[np.float64]:
    """Compute one-dimensional Fickian flux ``-kappa * dC/dx``."""

    values = as_1d(concentration, name="concentration")
    x = as_1d(space, name="space")
    if values.size != x.size or values.size < 3 or diffusivity < 0:
        raise ValidationError("invalid concentration grid or diffusivity")
    return -float(diffusivity) * np.gradient(values, x, edge_order=2)


def explicit_advection_diffusion_1d(
    initial: ArrayLike,
    space: ArrayLike,
    time: ArrayLike,
    *,
    diffusivity: float,
    velocity: float = 0.0,
    boundary: str = "periodic",
    check_stability: bool = True,
) -> FieldSolution:
    """Explicit finite-difference solution of ``u_t = kappa u_xx - v u_x``.

    Diffusion uses centered differences and advection uses first-order upwinding.
    Supported boundaries are ``periodic``, ``zero`` (Dirichlet), and ``reflecting``
    (zero normal derivative).
    """

    u0 = as_1d(initial, name="initial")
    x = as_1d(space, name="space")
    t = as_1d(time, name="time")
    if u0.size != x.size or x.size < 3 or t.size < 2:
        raise ValidationError("initial, space, and time grids have incompatible sizes")
    dx_values = np.diff(x)
    dt_values = np.diff(t)
    if not np.allclose(dx_values, dx_values[0]) or not np.allclose(dt_values, dt_values[0]):
        raise ValidationError("explicit solver requires uniform space and time grids")
    if np.any(dx_values <= 0) or np.any(dt_values <= 0):
        raise ValidationError("space and time must be strictly increasing")
    kappa = float(diffusivity)
    velocity = float(velocity)
    if kappa < 0:
        raise ValidationError("diffusivity must be nonnegative")
    if boundary not in {"periodic", "zero", "reflecting"}:
        raise ValidationError("boundary must be periodic, zero, or reflecting")
    dx = float(dx_values[0])
    dt = float(dt_values[0])
    diffusion_number = kappa * dt / dx**2
    courant = abs(velocity) * dt / dx
    if check_stability and 2 * diffusion_number + courant > 1 + 1e-12:
        raise ValidationError(
            f"explicit scheme is unstable: 2*kappa*dt/dx^2 + |v|*dt/dx = {2 * diffusion_number + courant:.3g} > 1"
        )

    values = np.empty((t.size, x.size), dtype=float)
    values[0] = u0
    for index in range(t.size - 1):
        current = values[index]
        if boundary == "periodic":
            left = np.roll(current, 1)
            right = np.roll(current, -1)
            diffusion = diffusion_number * (right - 2 * current + left)
            if velocity >= 0:
                advection = -velocity * dt / dx * (current - left)
            else:
                advection = -velocity * dt / dx * (right - current)
            values[index + 1] = current + diffusion + advection
        else:
            if boundary == "zero":
                padded = np.pad(current, 1, mode="constant")
            else:
                padded = np.pad(current, 1, mode="edge")
            left = padded[:-2]
            center = padded[1:-1]
            right = padded[2:]
            diffusion = diffusion_number * (right - 2 * center + left)
            if velocity >= 0:
                advection = -velocity * dt / dx * (center - left)
            else:
                advection = -velocity * dt / dx * (right - center)
            values[index + 1] = center + diffusion + advection
            if boundary == "zero":
                values[index + 1, [0, -1]] = 0.0
    return FieldSolution(
        x.copy(),
        t.copy(),
        values,
        {
            "method": "explicit_upwind",
            "diffusivity": kappa,
            "velocity": velocity,
            "boundary": boundary,
            "diffusion_number": diffusion_number,
            "courant_number": courant,
        },
    )


def fourier_advection_diffusion_periodic(
    initial: ArrayLike,
    space: ArrayLike,
    time: ArrayLike,
    *,
    diffusivity: float,
    velocity: float = 0.0,
) -> FieldSolution:
    """Spectral solution on a periodic, uniformly spaced domain."""

    u0 = as_1d(initial, name="initial")
    x = as_1d(space, name="space")
    t = as_1d(time, name="time")
    if u0.size != x.size or x.size < 2 or np.any(t < 0):
        raise ValidationError("invalid initial, space, or time grid")
    dx = np.diff(x)
    if not np.allclose(dx, dx[0]) or dx[0] <= 0:
        raise ValidationError("space must be a uniform increasing periodic grid")
    if diffusivity < 0:
        raise ValidationError("diffusivity must be nonnegative")
    wave_number = 2 * np.pi * np.fft.fftfreq(x.size, d=float(dx[0]))
    initial_hat = np.fft.fft(u0)
    values = np.vstack(
        [
            np.fft.ifft(initial_hat * np.exp((-diffusivity * wave_number**2 - 1j * velocity * wave_number) * current_time)).real
            for current_time in t
        ]
    )
    return FieldSolution(
        x.copy(),
        t.copy(),
        values,
        {"method": "fourier_periodic", "diffusivity": float(diffusivity), "velocity": float(velocity)},
    )


def particle_tracking(
    time: ArrayLike,
    *,
    particles: int,
    drift: float | Callable[[NDArray[np.float64], float], ArrayLike] = 0.0,
    variance_rate: float | Callable[[NDArray[np.float64], float], ArrayLike] = 1.0,
    initial: float | ArrayLike = 0.0,
    seed: int | np.random.Generator | None = None,
) -> ParticleTrackingResult:
    """Track particles with increments ``v dt + sqrt(D dt) Z``."""

    t = as_1d(time, name="time")
    if t.size < 2 or np.any(np.diff(t) <= 0) or particles < 1:
        raise ValidationError("time must increase and particles must be positive")
    if np.isscalar(initial):
        positions = np.empty((t.size, particles), dtype=float)
        positions[0] = float(initial)
    else:
        initial_array = as_1d(initial, name="initial")
        if initial_array.size != particles:
            raise ValidationError("initial array must contain one value per particle")
        positions = np.empty((t.size, particles), dtype=float)
        positions[0] = initial_array
    rng = get_rng(seed)
    for index, dt in enumerate(np.diff(t)):
        current = positions[index]
        current_time = float(t[index])
        velocity = np.asarray(drift(current, current_time) if callable(drift) else drift, dtype=float)
        dispersion = np.asarray(
            variance_rate(current, current_time) if callable(variance_rate) else variance_rate,
            dtype=float,
        )
        velocity = np.broadcast_to(velocity, current.shape)
        dispersion = np.broadcast_to(dispersion, current.shape)
        if np.any(dispersion < 0):
            raise ValidationError("variance_rate must be nonnegative")
        positions[index + 1] = current + velocity * dt + np.sqrt(dispersion * dt) * rng.standard_normal(particles)
    return ParticleTrackingResult(t.copy(), positions, {"method": "gaussian_particle_tracking", "particles": particles})


def histogram_density(samples: ArrayLike, *, bins: int | Sequence[float] = 50) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return histogram centers and a normalized density estimate."""

    values = as_1d(samples, name="samples")
    density, edges = np.histogram(values, bins=bins, density=True)
    return (edges[:-1] + edges[1:]) / 2, density


def interval_mass(samples: ArrayLike, lower: float, upper: float, *, total_mass: float = 1.0) -> float:
    """Estimate physical mass in ``(lower, upper]`` from equally weighted particles."""

    values = as_1d(samples, name="samples")
    if not lower < upper or total_mass < 0:
        raise ValidationError("require lower < upper and nonnegative total_mass")
    return float(total_mass * np.mean((values > lower) & (values <= upper)))
