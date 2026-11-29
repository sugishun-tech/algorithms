# minidb

A small C implementation of a file-backed hash table, inspired by Tkrzw's file hash DBM idea, but deliberately much smaller.

## Build

```sh
cc -O2 -Wall -Wextra -std=c11 -D_GNU_SOURCE -o minidb minidb.c
```

## CLI

```sh
./minidb init data.mdb [bucket_count]
./minidb set data.mdb KEY VALUE
./minidb get data.mdb KEY
```

`create` is accepted as an alias of `init`.

Keys and values are UTF-8 command-line strings. NUL bytes are not supported through this CLI API.

## Python

```python
from minidb import MiniDB

db = MiniDB.init("data.mdb", binary="./minidb")
db.set("hello", "world")
print(db.get("hello"))
```

## Design

- File-backed unordered key-value store.
- Fixed-size bucket table at the start of the file.
- FNV-1a 64-bit hash maps keys to buckets.
- `set` appends a new record and updates the bucket head pointer.
- `get` scans the bucket chain newest-first.
- Per-bucket POSIX byte-range locks via `fcntl`.
- `fdatasync` is called after `set` for conservative durability.

This is not Tkrzw. It is a minimal educational implementation of the file-hash-table portion only.

## E2E tests

The E2E test suite exercises the compiled CLI and the Python wrapper against real database files.
It covers:

- init/create and missing-key behavior
- UTF-8 keys and values
- overwrite semantics
- many-record insertion and lookup
- deliberate same-bucket hash collisions
- distinct-bucket records
- concurrent writers on the same bucket
- concurrent writers/readers across different buckets
- repeated concurrent overwrites followed by deterministic final write
- large values

Run:

```sh
make test
```

For a shorter local smoke test:

```sh
make quick-test
```
