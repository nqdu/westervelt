#!/usr/bin/env python3
"""Time per step of the runs in cases/: summary.py [--cases DIR] [name-prefix ...]

The step time leaves out the first 5 steps, as ../scaling_asi/collect.py does. Printed:
the median over the repeats, their spread (max/min - 1), and with an MPI profile the mean
time in MPI and the compute imbalance (slowest rank / mean).
"""
import argparse
import math
import re
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scaling_asi"))
from collect import WARMUP, grab, mpi_profile


def step_time(log, nstep):
    text = log.read_text()
    avgs = re.findall(r"average running time for each step is (\S+) seconds", text)
    norm = grab(r"max norm (?:displacement|pressure) = (\S+)", text)
    if len(avgs) != 2 or not (math.isfinite(norm) and norm > 0):
        raise ValueError(f"{log}: unfinished or diverged (max norm {norm})")
    total = grab(r"time elapsed = (\S+)", text)
    return 1e3 * (total - WARMUP * float(avgs[0])) / (nstep - WARMUP), norm


def read_case(d):
    meta = dict(kv.split("=") for kv in (d / "case.txt").read_text().split())
    runs = {}
    for log in sorted(d.glob("run_*_[0-9].log")):
        label, rep = log.stem[4:].rsplit("_", 1)
        t, norm = step_time(log, int(meta["nstep"]))
        prof = mpi_profile(d / f"mpi_{label}_{rep}.txt")
        runs.setdefault(label, []).append((t, norm, prof["mpi_frac_mean"], prof["compute_imbalance"]))
    return meta, runs


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cases", default=HERE / "cases", type=Path)
    ap.add_argument("prefixes", nargs="*", default=[""])
    args = ap.parse_args()
    print(f"{'case':34s} {'run':6s} {'ms/step':>8s} {'spread':>7s} {'MPI':>6s} {'imbal':>6s}  max norm")
    for d in sorted(args.cases.iterdir()):
        if not (d / "case.txt").exists() or not any(d.name.startswith(p) for p in args.prefixes):
            continue
        try:
            _, runs = read_case(d)
        except (OSError, ValueError) as e:
            print(f"{d.name:34s} UNUSABLE: {e}")
            continue
        for label, rs in sorted(runs.items(), reverse=True):    # old before new
            t = [r[0] for r in rs]
            med = lambda i: (f"{statistics.median(r[i] for r in rs):6.3f}"
                             if all(r[i] != "" for r in rs) else "     -")
            print(f"{d.name:34s} {label:6s} {statistics.median(t):8.2f} {max(t)/min(t)-1:7.1%} "
                  f"{med(2)} {med(3)}  {rs[0][1]:.7g}")


if __name__ == "__main__":
    main()
