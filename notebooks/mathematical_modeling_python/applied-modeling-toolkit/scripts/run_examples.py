"""Execute every public example in a clean subprocess."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    examples = sorted((root / "examples").glob("*.py"))
    environment = os.environ.copy()
    source_path = str(root / "src")
    environment["PYTHONPATH"] = source_path + os.pathsep + environment.get("PYTHONPATH", "")
    environment.setdefault("MPLBACKEND", "Agg")
    for example in examples:
        print(f"[example] {example.name}", flush=True)
        subprocess.run([sys.executable, str(example)], cwd=root, env=environment, check=True)
    print(f"Executed {len(examples)} examples successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
