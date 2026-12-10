#!/usr/bin/env python3
"""Collect the timings of the ASI scaling runs into results.csv.

Usage: collect.py [--dir DIR | --cases CASES --out CSV] [case-name-prefix ...]
       (defaults: cases/ and results.csv here, prefixes strong weak rep)

--dir DIR reads DIR/cases/ and writes DIR/results.csv (a machine-specific study
such as trillium_cpu/ keeps its own); --cases/--out name the two directly.
Reads <name>/{case.txt,stages.txt} and the solver log: the one case.txt names
(log=, the scaling_single_lib.sh studies), else run_asi.log, else run_fwd.log
(the PHYSICS=el/ac runs of lib.sh). Also mpi_prof.txt when the run had
rorqual/tools/libmpi_timer.so preloaded: then the time-loop split into MPI and
compute is added (mean over ranks of the MPI share, and the compute imbalance
max/mean over ranks). A case that
did not finish is an error, not a missing row: a scaling curve with a silently
dropped point reads as a better curve than the one that was measured.

The step time is taken after the warm-up. xasi prints its running average at
step 5 and at the last step, so

    t_step = (T_total - 5 * avg_5) / (nstep - 5)

which leaves out the first steps (first-touch, and on GPU the first launches).
"""
import argparse
import csv
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WARMUP = 5


def grab(pattern, text, cast=float, which=-1):
    found = re.findall(pattern, text)
    if not found:
        raise ValueError(f"pattern not found: {pattern}")
    return cast(found[which])


def read_case(d):
    meta = dict(kv.split("=") for kv in (d / "case.txt").read_text().split())
    # the log case.txt names (scaling_single_lib.sh: run_solve.log), else xasi's
    # run_asi.log, else run_fwd.log (lib.sh with PHYSICS=el/ac)
    logf = d / meta["log"] if "log" in meta else d / "run_asi.log"
    log = (logf if logf.exists() else d / "run_fwd.log").read_text()
    nstep = int(meta["nstep"])

    total = grab(r"time elapsed = (\S+)", log)
    avgs = re.findall(r"average running time for each step is (\S+) seconds", log)
    if len(avgs) != 2:
        raise ValueError(f"expected 2 running averages, found {len(avgs)}")
    avg5 = float(avgs[0])
    t_step = (total - WARMUP * avg5) / (nstep - WARMUP)

    # displacement for the solid solvers, pressure for xfwd_ac
    unorm = grab(r"max norm (?:displacement|pressure) = (\S+)", log)
    if not (math.isfinite(unorm) and unorm > 0.0):
        raise ValueError(f"max norm = {unorm}: the run diverged or did nothing")

    stages = dict(line.split() for line in (d / "stages.txt").read_text().splitlines())
    prof = mpi_profile(d / "mpi_prof.txt")
    return {
        "case": meta["name"],
        "study": meta["name"].split("_")[0],
        "backend": meta["backend"],
        "ne": int(meta["ne"]),
        "np": int(meta["np"]),
        "nstep": nstep,
        "elements": grab(r"no\. elemnts in total: (\d+)", log, int),
        "dof": grab(r"total dof: NDof = (\d+)", log, int),
        "dt": grab(r"Time step dt = (\S+)", log),
        "t_step": t_step,
        "t_step_warmup": avg5,
        "t_total": total,
        "t_mesh": int(stages["mesh"]),
        "t_db": int(stages["db"]),
        **prof,
    }


def mpi_profile(path):
    """Columns from mpi_prof.txt: blank when the run was not profiled (or np=1)."""
    keys = ("mpi_frac_mean", "mpi_frac_max", "wait_frac_mean", "compute_imbalance")
    if not path.exists():
        return dict.fromkeys(keys, "")
    rows = [list(map(float, l.split())) for l in path.read_text().splitlines()
            if l.strip() and not l.startswith("#")]
    rows = [r for r in rows if r[1] > 0.0]     # ranks with a halo
    if not rows:
        return dict.fromkeys(keys, "")
    mpi = [r[2] / r[1] for r in rows]
    wait = [r[3] / r[1] for r in rows]
    comp = [r[7] for r in rows]
    mean_comp = sum(comp) / len(comp)
    return {
        "mpi_frac_mean": sum(mpi) / len(mpi),
        "mpi_frac_max": max(mpi),
        "wait_frac_mean": sum(wait) / len(wait),
        "compute_imbalance": max(comp) / mean_comp if mean_comp > 0 else "",
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dir", help="study directory: DIR/cases in, DIR/results.csv out")
    ap.add_argument("--cases", help="case directory (default cases/ here)")
    ap.add_argument("--out", help="output CSV (default results.csv here)")
    ap.add_argument("prefixes", nargs="*", default=["strong", "weak", "rep"])
    args = ap.parse_args()
    base = Path(args.dir).resolve() if args.dir else HERE
    cases = Path(args.cases) if args.cases else base / "cases"
    prefixes = args.prefixes
    rows, bad = [], []
    for d in sorted(cases.iterdir()):
        if not any(d.name.startswith(p) for p in prefixes):
            continue
        try:
            rows.append(read_case(d))
        except (OSError, ValueError, KeyError) as e:
            bad.append(f"{d.name}: {e}")
    if bad:
        sys.exit("collect.py: unusable cases\n  " + "\n  ".join(bad))
    if not rows:
        sys.exit("collect.py: no cases found")

    rows.sort(key=lambda r: (r["study"], r["backend"], r["ne"], r["np"]))
    out = Path(args.out) if args.out else base / "results.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print(f"{'case':28s} {'elements':>9s} {'np':>4s} {'t_step [s]':>11s}")
    for r in rows:
        print(f"{r['case']:28s} {r['elements']:9d} {r['np']:4d} {r['t_step']:11.5f}")
    print(f"wrote {out} ({len(rows)} cases)")


if __name__ == "__main__":
    main()
