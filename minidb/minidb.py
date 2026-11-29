from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Optional, Union

PathLike = Union[str, Path]


class MiniDB:
    """Tiny Python wrapper around the C minidb binary.

    Keys and values are passed as UTF-8 command-line strings. Values containing
    NUL bytes are intentionally unsupported because this wrapper uses argv, not
    stdin or a binary protocol.
    """

    def __init__(self, db_path: PathLike, binary: PathLike = "minidb") -> None:
        self.db_path = str(db_path)
        self.binary = str(binary)

    @classmethod
    def init(cls, db_path: PathLike, buckets: int = 1_048_576, binary: PathLike = "minidb") -> "MiniDB":
        subprocess.run([str(binary), "init", str(db_path), str(buckets)], check=True)
        return cls(db_path, binary)

    def set(self, key: str, value: str) -> None:
        self._check_text(key, "key")
        self._check_text(value, "value")
        subprocess.run([self.binary, "set", self.db_path, key, value], check=True)

    def get(self, key: str, default: Optional[str] = None) -> Optional[str]:
        self._check_text(key, "key")
        proc = subprocess.run(
            [self.binary, "get", self.db_path, key],
            text=True,
            encoding="utf-8",
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        if proc.returncode == 0:
            return proc.stdout[:-1] if proc.stdout.endswith("\n") else proc.stdout
        if proc.returncode == 3:
            return default
        raise RuntimeError(proc.stderr.strip() or f"minidb get failed: {proc.returncode}")

    @staticmethod
    def _check_text(s: str, name: str) -> None:
        if not isinstance(s, str):
            raise TypeError(f"{name} must be str")
        if "\x00" in s:
            raise ValueError(f"{name} must not contain NUL")
