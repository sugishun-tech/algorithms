#!/usr/bin/env python3
"""End-to-end tests for minidb.

These tests exercise the compiled CLI and the Python wrapper.  They deliberately
avoid mocking the C binary because pretending file locking works while not using
files is how software becomes folklore.
"""
from __future__ import annotations

import concurrent.futures
import os
import random
import string
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BIN = Path(os.environ.get("MINIDB_BIN", ROOT / "minidb")).resolve()
PYMOD_DIR = Path(os.environ.get("MINIDB_PYMOD_DIR", ROOT)).resolve()

sys.path.insert(0, str(PYMOD_DIR))
from minidb import MiniDB  # noqa: E402

HEADER_SIZE = 4096
MAGIC = b"MINIDB01"
VERSION = 1
REC_MAGIC = 0x4D444252
REC_HEADER = struct.Struct("<IIIIQQ")


def fnv1a64(s: str) -> int:
    h = 1469598103934665603
    for b in s.encode("utf-8"):
        h ^= b
        h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return h or 1


def bucket_of(key: str, buckets: int) -> int:
    return fnv1a64(key) % buckets


def run_cmd(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(BIN), *args],
        check=check,
        text=True,
        encoding="utf-8",
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )


def find_keys_for_same_bucket(bucket: int, buckets: int, n: int) -> list[str]:
    keys: list[str] = []
    i = 0
    while len(keys) < n:
        k = f"collision-{bucket}-{i}"
        if bucket_of(k, buckets) == bucket:
            keys.append(k)
        i += 1
        if i > n * buckets * 100:
            raise RuntimeError("failed to find enough colliding keys")
    return keys


def find_keys_for_distinct_buckets(buckets: int, n: int) -> list[str]:
    by_bucket: dict[int, str] = {}
    i = 0
    while len(by_bucket) < n:
        k = f"distinct-{i}"
        by_bucket.setdefault(bucket_of(k, buckets), k)
        i += 1
        if i > n * buckets * 100:
            raise RuntimeError("failed to find enough distinct bucket keys")
    return list(by_bucket.values())


def read_header(path: Path) -> tuple[int, int, int]:
    with path.open("rb") as f:
        data = f.read(HEADER_SIZE)
    magic, version, _reserved, bucket_count, bucket_offset, data_offset = struct.unpack(
        "<8sIIQQQ", data[:40]
    )
    assert magic == MAGIC
    assert version == VERSION
    return bucket_count, bucket_offset, data_offset


def read_bucket_head(path: Path, bucket: int) -> int:
    bucket_count, bucket_offset, _data_offset = read_header(path)
    assert bucket < bucket_count
    with path.open("rb") as f:
        f.seek(bucket_offset + bucket * 8)
        return struct.unpack("<Q", f.read(8))[0]


def read_chain_keys(path: Path, bucket: int, max_items: int = 100000) -> list[str]:
    _bucket_count, _bucket_offset, data_offset = read_header(path)
    keys: list[str] = []
    pos = read_bucket_head(path, bucket)
    with path.open("rb") as f:
        seen: set[int] = set()
        while pos:
            if pos in seen:
                raise AssertionError("cycle in bucket chain")
            seen.add(pos)
            if pos < data_offset:
                raise AssertionError("record pointer before data region")
            f.seek(pos)
            rh = f.read(REC_HEADER.size)
            magic, klen, vlen, _reserved, _hash, next_pos = REC_HEADER.unpack(rh)
            if magic != REC_MAGIC:
                raise AssertionError("bad record magic")
            key = f.read(klen).decode("utf-8")
            f.seek(vlen, os.SEEK_CUR)
            keys.append(key)
            pos = next_pos
            if len(keys) > max_items:
                raise AssertionError("bucket chain too long")
    return keys


class MiniDBE2ETest(unittest.TestCase):
    def setUp(self) -> None:
        if not BIN.exists():
            self.fail(f"minidb binary not found: {BIN}")
        self.tmp = tempfile.TemporaryDirectory()
        self.work = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def db_path(self, name: str = "test.mdb") -> Path:
        return self.work / name

    def test_init_create_and_missing_key(self) -> None:
        db = self.db_path()
        run_cmd("init", str(db), "32")
        self.assertTrue(db.exists())
        bucket_count, bucket_offset, data_offset = read_header(db)
        self.assertEqual(bucket_count, 32)
        self.assertEqual(bucket_offset, HEADER_SIZE)
        self.assertEqual(data_offset, HEADER_SIZE + 32 * 8)

        missing = run_cmd("get", str(db), "missing", check=False)
        self.assertEqual(missing.returncode, 3)
        self.assertEqual(missing.stdout, "")

        db2 = self.db_path("created.mdb")
        run_cmd("create", str(db2), "16")
        self.assertTrue(db2.exists())

    def test_cli_utf8_set_get_and_overwrite(self) -> None:
        db = self.db_path()
        run_cmd("init", str(db), "64")
        cases = {
            "hello": "world",
            "こんにちは": "世界",
            "emoji-😺": "value-🐾",
            "space key": "space value",
            "記号!@#": "値=1&x=2",
        }
        for key, value in cases.items():
            run_cmd("set", str(db), key, value)
        for key, value in cases.items():
            got = run_cmd("get", str(db), key)
            self.assertEqual(got.stdout, value + "\n")

        run_cmd("set", str(db), "hello", "new-world")
        self.assertEqual(run_cmd("get", str(db), "hello").stdout, "new-world\n")

    def test_python_wrapper_e2e(self) -> None:
        db_path = self.db_path()
        db = MiniDB.init(db_path, buckets=64, binary=BIN)
        db.set("日本語キー", "日本語値")
        db.set("same", "old")
        db.set("same", "new")
        self.assertEqual(db.get("日本語キー"), "日本語値")
        self.assertEqual(db.get("same"), "new")
        self.assertIsNone(db.get("missing"))
        self.assertEqual(db.get("missing", default="DEFAULT"), "DEFAULT")

    def test_quantity_many_records(self) -> None:
        db = self.db_path()
        run_cmd("init", str(db), "4096")
        n = int(os.environ.get("MINIDB_TEST_RECORDS", "2000"))
        rng = random.Random(12345)
        expected: dict[str, str] = {}
        for i in range(n):
            key = f"k-{i:06d}-{rng.randrange(10**9)}"
            value = f"v-{i:06d}-{rng.randrange(10**9)}-日本語"
            expected[key] = value
            run_cmd("set", str(db), key, value)

        sample_keys = list(expected.keys())[:: max(1, n // 500)]
        for key in sample_keys:
            self.assertEqual(run_cmd("get", str(db), key).stdout, expected[key] + "\n")

    def test_same_hash_bucket_collision_chain(self) -> None:
        buckets = 8
        db = self.db_path()
        run_cmd("init", str(db), str(buckets))
        target_bucket = 3
        keys = find_keys_for_same_bucket(target_bucket, buckets, 40)
        self.assertTrue(all(bucket_of(k, buckets) == target_bucket for k in keys))

        for i, key in enumerate(keys):
            run_cmd("set", str(db), key, f"value-{i}")
        # Overwrite a middle key to prove newest matching record wins inside a collision chain.
        run_cmd("set", str(db), keys[17], "value-17-new")

        for i, key in enumerate(keys):
            expected = "value-17-new" if i == 17 else f"value-{i}"
            self.assertEqual(run_cmd("get", str(db), key).stdout, expected + "\n")

        chain = read_chain_keys(db, target_bucket)
        self.assertEqual(chain[0], keys[17])
        for key in keys:
            self.assertIn(key, chain)

    def test_different_hash_buckets(self) -> None:
        buckets = 128
        db = self.db_path()
        run_cmd("init", str(db), str(buckets))
        keys = find_keys_for_distinct_buckets(buckets, 64)
        seen = {bucket_of(k, buckets) for k in keys}
        self.assertEqual(len(seen), len(keys))

        for key in keys:
            b = bucket_of(key, buckets)
            run_cmd("set", str(db), key, f"bucket-{b}")

        for key in keys:
            b = bucket_of(key, buckets)
            self.assertEqual(run_cmd("get", str(db), key).stdout, f"bucket-{b}\n")
            self.assertNotEqual(read_bucket_head(db, b), 0)

    def test_parallel_same_bucket_writers(self) -> None:
        buckets = 4
        db = self.db_path()
        run_cmd("init", str(db), str(buckets))
        keys = find_keys_for_same_bucket(1, buckets, 120)

        def set_one(item: tuple[int, str]) -> None:
            i, key = item
            run_cmd("set", str(db), key, f"parallel-same-{i}")

        with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
            list(ex.map(set_one, enumerate(keys)))

        for i, key in enumerate(keys):
            self.assertEqual(run_cmd("get", str(db), key).stdout, f"parallel-same-{i}\n")

    def test_parallel_different_bucket_writers_and_readers(self) -> None:
        buckets = 256
        db = self.db_path()
        run_cmd("init", str(db), str(buckets))
        keys = find_keys_for_distinct_buckets(buckets, 160)

        def set_one(item: tuple[int, str]) -> str:
            i, key = item
            value = f"parallel-diff-{i}-{bucket_of(key, buckets)}"
            run_cmd("set", str(db), key, value)
            return value

        with concurrent.futures.ThreadPoolExecutor(max_workers=24) as ex:
            values = list(ex.map(set_one, enumerate(keys)))

        def get_one(item: tuple[str, str]) -> None:
            key, value = item
            self.assertEqual(run_cmd("get", str(db), key).stdout, value + "\n")

        with concurrent.futures.ThreadPoolExecutor(max_workers=24) as ex:
            list(ex.map(get_one, zip(keys, values)))

    def test_parallel_repeated_overwrites_last_writer_wins_after_quiescence(self) -> None:
        buckets = 32
        db = self.db_path()
        run_cmd("init", str(db), str(buckets))
        key = "hot-key-同時更新"
        values = [f"value-{i:03d}" for i in range(80)]

        # Launch concurrent writers, then perform one final deterministic write.
        # During the race, no total order is promised to callers. After locks drain,
        # the final write must be visible.
        with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
            list(ex.map(lambda v: run_cmd("set", str(db), key, v), values))
        run_cmd("set", str(db), key, "final")
        self.assertEqual(run_cmd("get", str(db), key).stdout, "final\n")

    def test_large_values(self) -> None:
        db = self.db_path()
        run_cmd("init", str(db), "64")
        key = "large"
        value = "".join(random.Random(7).choices(string.ascii_letters + string.digits, k=65536))
        run_cmd("set", str(db), key, value)
        self.assertEqual(run_cmd("get", str(db), key).stdout, value + "\n")


if __name__ == "__main__":
    unittest.main(verbosity=2)
