#!/usr/bin/env python3
"""Compare two GASI seismogram sets.

Usage: check_gasi.py <dirA> <dirB> <label> <rtol>

Both runs record the same receivers for the same number of steps, so the
comparison is element-wise on every dataset the two have in common. The
tolerance is relative to the peak amplitude of the reference run, because the
quantity of interest is whether the traces agree, not whether a near-zero
sample agrees in its own right.
"""
import glob
import os
import sys

import h5py
import numpy as np


def load(d):
    out = {}
    for f in sorted(glob.glob(os.path.join(d, "seismograms_*.h5"))):
        base = os.path.basename(f)
        with h5py.File(f, "r") as h:
            def visit(name, obj):
                if isinstance(obj, h5py.Dataset) and obj.dtype.kind == "f":
                    out[f"{base}:{name}"] = np.asarray(obj[...], dtype=np.float64)
            h.visititems(visit)
    return out


def main():
    da, db, label, rtol = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
    A, B = load(da), load(db)

    shared = sorted(set(A) & set(B))
    if not shared:
        print(f"FAIL [{label}]: no comparable datasets in {da} and {db}")
        return 1

    # One scale for everything: the peak amplitude of the reference run across
    # all traces. Normalising each trace by its own peak would judge a null
    # component -- e.g. the z trace of an x-directed force on the x axis, which
    # is zero by symmetry -- against its own round-off, and report O(1) for what
    # is numerical dust.
    scale = max((np.abs(A[k]).max() for k in shared), default=0.0)
    if scale == 0.0:
        print(f"FAIL [{label}]: the reference run produced no signal at all")
        return 1

    worst, worst_name, nchecked = -1.0, "", 0
    for k in shared:
        a, b = A[k], B[k]
        if a.shape != b.shape:
            print(f"FAIL [{label}]: {k} shape {a.shape} vs {b.shape}")
            return 1
        e = np.abs(a - b).max() / scale
        nchecked += 1
        if e > worst:
            worst, worst_name = e, k

    if nchecked == 0:
        print(f"FAIL [{label}]: every dataset was all-zero; the runs produced no signal")
        return 1
    print(f"   {label}: {nchecked} datasets, peak amplitude {scale:.3e}, "
          f"worst difference {worst:.3e} of peak (in {worst_name})")
    if worst > rtol:
        print(f"FAIL [{label}]: {worst:.3e} > {rtol:.0e}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
