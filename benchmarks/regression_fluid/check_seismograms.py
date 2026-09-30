#!/usr/bin/env python3
"""Deterministic numerical digest of an HDF5 seismogram file.

HDF5 file layout (chunk allocation, metadata order) is not reproducible across
runs, so hashing the file bytes is not a regression test. This walks every
dataset in the file, hashes name + dtype + shape + raw array bytes in sorted
name order, and prints one hex digest.

Usage:
    check_seismograms.py <file.h5> [expected_digest]

With an expected digest it exits non-zero on mismatch; without one it just
prints the digest, which is how a baseline is recorded.
"""

import hashlib
import sys

import h5py
import numpy as np


def digest(path: str) -> str:
    h = hashlib.sha256()
    entries = []

    with h5py.File(path, "r") as f:
        def collect(name, obj):
            if isinstance(obj, h5py.Dataset):
                arr = np.ascontiguousarray(obj[()])
                entries.append(
                    (name, str(arr.dtype), arr.shape, arr.tobytes())
                )

        f.visititems(collect)

    for name, dtype, shape, raw in sorted(entries):
        h.update(name.encode())
        h.update(dtype.encode())
        h.update(str(shape).encode())
        h.update(raw)
    return h.hexdigest()


def main() -> int:
    if len(sys.argv) not in (2, 3):
        print(__doc__.strip())
        return 2

    got = digest(sys.argv[1])
    if len(sys.argv) == 3:
        expected = sys.argv[2].strip()
        if got != expected:
            print(f"FAILED: {sys.argv[1]}")
            print(f"  expected {expected}")
            print(f"  got      {got}")
            return 1
        print(f"OK: {sys.argv[1]} {got}")
    else:
        print(got)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
