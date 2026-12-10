#!/usr/bin/env python3
"""Per-phase compute from the mpi_trace_<rank>.txt files of libmpi_timer_trace.so.

An xasi step arms four persistent request sets, in this order:
  0 fluid receives, 1 fluid sends   (acsol->exchange_send)
  2 solid receives, 3 solid sends   (elsol->exchange_send)
so the step splits into two phases between halo syncs:
  A = Startall 0 -> Startall 2: solid boundary forces, fluid interior, the fluid
      wait, the fluid mass inverse, ac2el
  B = Startall 2 -> next 0: solid interior, the solid wait, the solid mass
      inverse, the next predictor, fluid boundary forces, el2ac
Compute of a phase = its wall time minus the halo wait inside it.

  python3 rorqual/analyze_trace.py trace_r2/trace_cpu_ne132_np64 [...]
"""
import argparse
import glob
import os
import re

import numpy as np

PER_STEP = 4


def load(case):
    files = glob.glob(os.path.join(case, "mpi_trace_*.txt"))
    ranks = sorted(int(re.search(r"_(\d+)\.txt$", f)[1]) for f in files)
    data = {r: np.loadtxt(os.path.join(case, f"mpi_trace_{r}.txt")) for r in ranks}
    n = {len(d) for d in data.values()}
    if len(n) != 1 or next(iter(n)) % PER_STEP != 0:
        raise SystemExit(f"{case}: Startall counts {sorted(n)} are not one multiple of {PER_STEP}")
    return ranks, data


def phases(d, skip):
    t, w = d[:, 0], d[:, 1]
    s0 = np.arange(0, len(t) - PER_STEP, PER_STEP)          # steps with a next step
    a = (t[s0 + 2] - t[s0]) - (w[s0 + 2] - w[s0])
    b = (t[s0 + 4] - t[s0 + 2]) - (w[s0 + 4] - w[s0 + 2])
    wall = t[s0 + 4] - t[s0]
    return a[skip:], b[skip:], wall[skip:]


def report(case, skip):
    ranks, data = load(case)
    A, B, W = zip(*(phases(data[r], skip) for r in ranks))
    A, B, W = np.array(A), np.array(B), np.array(W)          # (rank, step), s
    ms = 1e3
    a_r, b_r = A.mean(axis=1), B.mean(axis=1)
    step = W.mean(axis=0)                                     # same on every rank, near enough
    print(f"\n### {os.path.basename(case)}: {len(ranks)} ranks, {A.shape[1]} steps after skipping {skip}")
    print(f"  step wall       {step.mean()*ms:8.3f} ms (median {np.median(step)*ms:.3f}, max {step.max()*ms:.3f})")
    print(f"  phase A compute mean {a_r.mean()*ms:7.3f}  max {a_r.max()*ms:7.3f} (r{ranks[a_r.argmax()]})")
    print(f"  phase B compute mean {b_r.mean()*ms:7.3f}  max {b_r.max()*ms:7.3f} (r{ranks[b_r.argmax()]})")
    tot = a_r + b_r
    print(f"  A+B per rank    mean {tot.mean()*ms:7.3f}  max {tot.max()*ms:7.3f} (r{ranks[tot.argmax()]})")
    print(f"  bounds: perfect balance {tot.mean()*ms:.3f} | one-phase max(A+B) {tot.max()*ms:.3f}"
          f" | two-phase max(A)+max(B) {(a_r.max()+b_r.max())*ms:.3f} | measured {step.mean()*ms:.3f}")
    # the slowest rank over time: is its excess every step or a few steps?
    r = tot.argmax()
    ex = (A[r] + B[r]) - (A + B).mean(axis=0)
    q = np.percentile(ex, [10, 50, 90]) * ms
    big = np.argsort(ex)[-5:][::-1]
    print(f"  r{ranks[r]} excess over the rank mean per step: p10 {q[0]:.3f} p50 {q[1]:.3f} p90 {q[2]:.3f} ms,"
          f" sum {ex.sum():.3f} s; largest steps "
          + ", ".join(f"{skip+i}:{ex[i]*ms:.2f}" for i in big))
    print("  rank  A ms    B ms   A+B ms")
    order = np.argsort(-tot)
    for i in list(order[:6]) + list(order[-3:]):
        print(f"  r{ranks[i]:<4d}{a_r[i]*ms:6.3f}  {b_r[i]*ms:6.3f}  {tot[i]*ms:6.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cases", nargs="+")
    ap.add_argument("--skip", type=int, default=10, help="leading steps to drop (warm-up)")
    args = ap.parse_args()
    for c in args.cases:
        report(c, args.skip)


if __name__ == "__main__":
    main()
