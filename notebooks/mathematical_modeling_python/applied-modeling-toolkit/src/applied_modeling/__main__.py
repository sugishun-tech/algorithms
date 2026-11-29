"""Small command-line diagnostics for installation and examples."""

from __future__ import annotations

import argparse
import platform
import sys

import matplotlib
import numpy
import pandas
import scipy
import sympy

from . import __version__
from .optimization import global_scalar_optimize


def doctor() -> int:
    """Print versions of the package and its numerical dependencies."""

    rows = {
        "applied-modeling": __version__,
        "python": platform.python_version(),
        "numpy": numpy.__version__,
        "scipy": scipy.__version__,
        "pandas": pandas.__version__,
        "sympy": sympy.__version__,
        "matplotlib": matplotlib.__version__,
    }
    width = max(map(len, rows))
    for name, version in rows.items():
        print(f"{name:<{width}} : {version}")
    return 0


def demo() -> int:
    """Run a deterministic scalar-optimization smoke test."""

    result = global_scalar_optimize(lambda x: (x - 3.0) ** 2 + 2.0, (-10.0, 10.0))
    print(f"minimum at x={result.x[0]:.6g}, objective={result.objective:.6g}")
    return 0 if result.success else 1


def main(argv: list[str] | None = None) -> int:
    """Dispatch the command-line interface and return a process status code."""

    parser = argparse.ArgumentParser(prog="applied-modeling")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("doctor", help="print the installed scientific-Python stack")
    subparsers.add_parser("demo", help="run a tiny optimization smoke test")
    args = parser.parse_args(argv)
    return doctor() if args.command == "doctor" else demo()


if __name__ == "__main__":
    sys.exit(main())
