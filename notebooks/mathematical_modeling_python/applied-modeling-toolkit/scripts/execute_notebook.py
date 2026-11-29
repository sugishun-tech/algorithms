"""Execute the quick-tour notebook in place and fail on the first error."""

from __future__ import annotations

from pathlib import Path
import sys

import nbformat
from nbclient import NotebookClient


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    path = root / "notebooks" / "quick_tour.ipynb"
    notebook = nbformat.read(path, as_version=4)
    client = NotebookClient(
        notebook,
        timeout=600,
        kernel_name="python3",
        resources={"metadata": {"path": str(root)}},
    )
    client.execute()
    nbformat.write(notebook, path)
    print(f"Executed {path.relative_to(root)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
