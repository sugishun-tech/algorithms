"""Classical and fractional diffusion calculations."""

import numpy as np
from scipy.integrate import trapezoid

from applied_modeling.pde import (
    fractional_diffusion_periodic,
    gaussian_point_source,
    interval_mass,
    particle_tracking,
)


space = np.linspace(-20, 20, 4001)
density = gaussian_point_source(space, time=3, variance_rate=2, drift=1.5)
assert abs(trapezoid(density, space) - 1) < 1e-8

particles = particle_tracking(
    np.linspace(0, 3, 301),
    particles=20_000,
    drift=1.5,
    variance_rate=2,
    seed=2,
)
central_mass = interval_mass(particles.final_positions, 0, 9)

periodic_space = np.linspace(0, 2 * np.pi, 256, endpoint=False)
initial = np.sin(3 * periodic_space)
fractional = fractional_diffusion_periodic(
    initial,
    periodic_space,
    [0, 0.2],
    alpha=1.5,
    dispersion=0.5,
)
assert fractional.values.shape == (2, 256)

print(f"particle mean: {particles.final_positions.mean():.3f}")
print(f"particle variance: {particles.final_positions.var():.3f}")
print(f"mass in (0, 9]: {central_mass:.3f}")
