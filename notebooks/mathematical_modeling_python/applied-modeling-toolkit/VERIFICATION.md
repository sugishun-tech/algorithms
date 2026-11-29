# Verification report

This file records the checks performed for release `0.1.0` on 2026-07-31.
It is not a claim that every numerical model is valid for every application;
it records reproducible software checks for this repository.

## Environment used

- Python 3.13.5
- NumPy 2.3.5
- SciPy 1.17.0
- pandas 2.2.3
- SymPy 1.14.0
- Matplotlib 3.10.8

The package metadata supports Python 3.10 and newer. The GitHub Actions workflow
contains a Python 3.10, 3.12, and 3.13 test matrix, a declared-minimum-dependency
job, and a distribution-build job. Only the environment listed above was executed
while preparing this archive.

## Checks completed

| Check | Command | Result |
|---|---|---|
| Editable package installation | `python -m pip install -e . --no-deps --no-build-isolation` | Passed |
| Unit and numerical tests | `python -m pytest -q` | 52 passed |
| Example scripts | `python scripts/run_examples.py` | 6 examples passed |
| Notebook execution | `python scripts/execute_notebook.py` | `notebooks/quick_tour.ipynb` passed |
| CLI diagnostics | `python -m applied_modeling doctor` | Passed |
| CLI optimization smoke test | `python -m applied_modeling demo` | Passed |
| Byte-code compilation | `python -m compileall -q src tests examples scripts` | Passed |
| README Python snippets | Execute each of 8 Python code blocks independently | Passed |
| Source distribution build | `setuptools.build_meta.build_sdist("dist")` | Passed; repository docs, examples, tests, and notebook included |
| Wheel build | `python -m pip wheel . --no-deps --no-build-isolation` | Passed |
| Wheel import smoke test | Install wheel into a separate target directory and import from there | Passed |

## Numerical properties covered by tests

The tests include known optima and roots, LP/MILP feasibility and dual output,
ODE convergence, continuous and discrete eigenvalue stability criteria, Markov
stationary and absorption calculations, OLS coefficients and prediction,
autoregressive fitting, Monte Carlo uncertainty, probability propagation,
diffusion mass conservation, Fourier eigenmodes, particle moments, and
fractional-operator checks.

## Reproducibility

Randomized tests and examples use explicit `numpy.random.Generator` instances
or fixed seeds. They do not rely on NumPy's process-global random state.
