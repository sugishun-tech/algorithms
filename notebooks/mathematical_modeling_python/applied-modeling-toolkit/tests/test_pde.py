import numpy as np
from scipy.integrate import trapezoid

from applied_modeling.pde import (
    centered_pareto_jumps,
    explicit_advection_diffusion_1d,
    fourier_advection_diffusion_periodic,
    fractional_diffusion_periodic,
    fractional_laplacian_periodic,
    fractional_particle_tracking,
    gaussian_point_source,
    grunwald_letnikov_derivative,
    grunwald_letnikov_weights,
    histogram_density,
    interval_mass,
    particle_tracking,
    stable_density,
    stable_levy_motion,
)


def test_gaussian_point_source_mass_mean_variance():
    x = np.linspace(-20, 20, 20001)
    density = gaussian_point_source(x, 2.0, variance_rate=3.0, drift=1.5, mass=2.0)
    mass = trapezoid(density, x)
    mean = trapezoid(x * density, x) / mass
    variance = trapezoid((x - mean) ** 2 * density, x) / mass
    assert abs(mass - 2) < 1e-5
    assert abs(mean - 3) < 1e-4
    assert abs(variance - 6) < 1e-3


def test_explicit_and_fourier_diffusion_mass_conservation():
    x = np.linspace(0, 1, 200, endpoint=False)
    initial = np.exp(-200 * (x - 0.5) ** 2)
    t = np.linspace(0, 0.001, 101)
    explicit = explicit_advection_diffusion_1d(initial, x, t, diffusivity=0.01, boundary="periodic")
    spectral = fourier_advection_diffusion_periodic(initial, x, [0, 0.001], diffusivity=0.01)
    assert np.isclose(explicit.values[-1].sum(), initial.sum(), rtol=1e-10)
    assert np.isclose(spectral.values[-1].sum(), initial.sum(), rtol=1e-10)
    assert np.linalg.norm(explicit.values[-1] - spectral.values[-1], ord=np.inf) < 5e-4


def test_gaussian_particle_tracking_statistics_and_helpers():
    t = np.linspace(0, 2, 201)
    result = particle_tracking(t, particles=50000, drift=1.0, variance_rate=2.0, seed=12)
    final = result.final_positions
    assert abs(final.mean() - 2) < 0.03
    assert abs(final.var() - 4) < 0.08
    centers, density = histogram_density(final, bins=30)
    assert centers.size == density.size == 30
    probability = interval_mass(final, -100, 100)
    assert probability == 1.0


def test_fractional_weights_and_derivative_constant():
    weights = grunwald_letnikov_weights(1.0, 4).values
    assert np.allclose(weights, [1, -1, 0, 0])
    values = np.arange(10, dtype=float)
    derivative = grunwald_letnikov_derivative(values, 1.0, 1.0)
    assert np.allclose(derivative[1:], 1)


def test_fractional_laplacian_and_diffusion_fft():
    n = 256
    x = np.linspace(0, 2 * np.pi, n, endpoint=False)
    values = np.sin(3 * x)
    laplacian = fractional_laplacian_periodic(values, 2 * np.pi, 2.0)
    assert np.allclose(laplacian, -9 * values, atol=1e-10)
    solution = fractional_diffusion_periodic(values, x, [0, 0.2], alpha=2, dispersion=0.5)
    expected = np.exp(-0.5 * 9 * 0.2) * values
    assert np.allclose(solution.values[-1], expected, atol=1e-10)


def test_stable_density_and_motion():
    x = np.linspace(-100, 100, 20001)
    density = stable_density(x, 1.0, alpha=2.0, dispersion=1.0)
    assert abs(trapezoid(density, x) - 1) < 1e-4
    motion = stable_levy_motion([0, 0.5, 1], paths=10, alpha=1.8, seed=13)
    assert motion.positions.shape == (3, 10)


def test_power_law_particle_tracking():
    jumps = centered_pareto_jumps(1.5, 1.0, 200000, seed=14)
    assert abs(jumps.mean()) < 0.08
    result = fractional_particle_tracking([0, 1, 2], particles=1000, alpha=1.5, minimum_jump=0.1, seed=14)
    assert result.positions.shape == (3, 1000)
