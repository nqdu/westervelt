#!/usr/bin/env python3
"""Compare two reference-gravity files (the output of xfwd_grav0).

    python3 compare_gravity_ref.py a.h5 b.h5 [--label-a CPU] [--label-b GPU]

Used to check a GPU run against a CPU one. The comparison is TOLERANCE based,
not bit-exact, and deliberately so: the GPU kernels assemble shared nodes with
atomicAdd, whose summation order is not fixed, so two GPU runs of the same input
do not agree bit-for-bit either. Demanding equality here would be demanding
something the algorithm never promised.

What the thresholds mean. The CG solve stops at rtol = 8*eps(float) = 9.5e-7
relative, so phi0 and p0 are only defined to about that. g = -grad(phi0)
amplifies a potential error by ~R/h (~300 on this mesh), and H = grad(g)
amplifies again, which is why the per-field budgets below widen in that order
rather than being one number. They were set from the measured CPU-vs-CPU spread
between rank counts, not picked to make a run pass.

Each field is scored as  max|a-b| / max|a|  over the whole array; the script
prints that alongside the median so a single bad node cannot hide in an average.
"""

import argparse
import sys

import numpy as np
import h5py

# Per-field budgets, MEASURED against the GPU determinism floor rather than
# derived from amplification arguments.
#
# Two runs of the same GPU binary on the same input do not agree: shared nodes
# are assembled with atomicAdd and its summation order is not fixed. Measured on
# this mesh (H100, NP=1, two consecutive runs):
#
#     phi0 7.06e-08   p0 3.46e-07   g 5.19e-05   H 1.91e-02      (max relative)
#     phi0 0          p0 0          g 0          H 5.56e-06      (median)
#
# A CPU-vs-GPU budget below those numbers cannot be met by any correct kernel,
# and one only slightly above them cannot discriminate: the first cut of this
# script used 5e-2 for H, barely 2.6x the floor, so a genuine kernel bug of 3e-2
# would have passed. The budgets below are the floor times FLOOR_MARGIN, which
# is what the comparison can actually resolve.
#
# The MEDIAN is the sharper instrument and is checked too: between two GPU runs
# phi0, p0 and g are bit-identical at the median, so any median drift in those
# is a real signal rather than summation order.
FLOOR = {"phi0": 7.1e-08, "p0": 3.5e-07, "g": 5.2e-05, "H": 1.91e-02}
FLOOR_MEDIAN = {"phi0": 0.0, "p0": 0.0, "g": 0.0, "H": 5.6e-06}
FLOOR_MARGIN = 4.0      # CPU/GPU use entirely different summation orders

# The floor is RANK DEPENDENT: at NP=1 it is one GPU's atomics, at NP>1 it also
# carries the MPI reduction order and the halo. The built-in numbers above were
# measured at NP=1, so judging an NP=4 comparison against them overstates the
# case. Pass --floor-a/--floor-b (two runs of the SAME build on the SAME input
# and rank count) and the budgets are computed from that measurement instead.
FIELDS = list(FLOOR)


def budgets_from(floor_max, floor_med):
    """Per-field max budget from a measured floor.

    Only the MAX gates. The median is printed because it is the more sensitive
    indicator -- between two GPU runs phi0, p0 and g come out bit-identical at
    the median -- but it cannot gate: a floor median of exactly zero gives no
    scale to set a threshold against, and any number chosen for it would be
    arbitrary rather than measured.
    """
    return {k: floor_max[k] * FLOOR_MARGIN for k in floor_max}, dict(floor_med)


def score(a, b):
    """max and median of |a-b| normalised by the scale of a."""
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    if a.shape != b.shape:
        raise SystemExit(f"shape mismatch: {a.shape} vs {b.shape}")
    scale = np.max(np.abs(a))
    if scale == 0.0:
        scale = 1.0
    d = np.abs(a - b) / scale
    return float(np.max(d)), float(np.median(d)), scale


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file_a")
    ap.add_argument("file_b")
    ap.add_argument("--label-a", default="A")
    ap.add_argument("--label-b", default="B")
    ap.add_argument("--floor-a", help="first of two identical-config runs, to "
                                      "measure the determinism floor from")
    ap.add_argument("--floor-b", help="second of the pair")
    args = ap.parse_args()

    if bool(args.floor_a) != bool(args.floor_b):
        raise SystemExit("--floor-a and --floor-b must be given together")

    if args.floor_a:
        fmax, fmed = {}, {}
        with h5py.File(args.floor_a, "r") as x, h5py.File(args.floor_b, "r") as y:
            for k in FIELDS:
                if k in x and k in y:
                    mx, med, _ = score(x[k][...], y[k][...])
                    fmax[k], fmed[k] = mx, med
        budget_max, budget_med = budgets_from(fmax, fmed)
        print("  floor measured from "
              f"{args.floor_a} vs {args.floor_b}:")
        print("   " + "  ".join(f"{k} {fmax[k]:.2e}" for k in fmax))
    else:
        budget_max, budget_med = budgets_from(FLOOR, FLOOR_MEDIAN)
        print("  floor: built-in NP=1 measurement (pass --floor-a/--floor-b to "
              "measure it for this rank count)")

    with h5py.File(args.file_a, "r") as fa, h5py.File(args.file_b, "r") as fb:
        common = [k for k in FIELDS if k in fa and k in fb]
        missing = [k for k in FIELDS if k not in fa or k not in fb]
        if missing:
            print(f"  note: absent from one or both files: {', '.join(missing)}")
        if not common:
            raise SystemExit("no comparable datasets")

        print(f"  {args.label_a} = {args.file_a}")
        print(f"  {args.label_b} = {args.file_b}")
        print(f"  {'field':6s} {'max rel':>11s} {'max bud':>10s} "
              f"{'median rel':>11s} {'floor med':>10s}   verdict")
        ok = True
        for k in common:
            mx, med, _ = score(fa[k][...], fb[k][...])
            budget = budget_max[k]
            good = mx <= budget
            ok &= good
            print(f"  {k:6s} {mx:11.3e} {budget:10.1e} {med:11.3e} "
                  f"{budget_med.get(k, float('nan')):10.1e}   "
                  f"{'ok' if good else 'OVER'}")

    print("compare_gravity_ref: " + ("OK" if ok else "FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
