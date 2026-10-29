#!/usr/bin/env python3
"""Collect the timings of the GASI scaling runs into results.csv.

Usage: collect.py [case-name-prefix ...]      (default: strong weak rep)

Reads cases/<name>/{case.txt,run_gasi.log,run_grav0.log,stages.txt}. A case that
did not finish is an error, not a missing row: a scaling curve with a silently
dropped point reads as a better curve than the one that was measured.

The step time is taken after the warm-up. xgasi prints its running average at
step 5 and at the last step, so

    t_step = (T_total - 5 * avg_5) / (nstep - 5)

which leaves out the first steps (first-touch, and on GPU the first launches).
"""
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
    log = (d / "run_gasi.log").read_text()
    grav = (d / "run_grav0.log").read_text()
    nstep = int(meta["nstep"])

    total = grab(r"time elapsed = (\S+)", log)
    avgs = re.findall(r"average running time for each step is (\S+) seconds", log)
    if len(avgs) != 2:
        raise ValueError(f"expected 2 running averages, found {len(avgs)}")
    avg5 = float(avgs[0])
    t_step = (total - WARMUP * avg5) / (nstep - WARMUP)

    unorm = grab(r"max norm displacement = (\S+)", log)
    if not (math.isfinite(unorm) and unorm > 0.0):
        raise ValueError(f"max norm displacement = {unorm}: the run diverged or did nothing")

    stages = dict(line.split() for line in (d / "stages.txt").read_text().splitlines())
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
        "cg_ref_potential": grab(r"reference potential solved, CG iterations = (\d+)", grav, int),
        "t_mesh": int(stages["mesh"]),
        "t_db": int(stages["db"]),
        "t_grav0": int(stages["grav0"]),
    }


def main():
    prefixes = sys.argv[1:] or ["strong", "weak", "rep"]
    rows, bad = [], []
    for d in sorted((HERE / "cases").iterdir()):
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
    out = HERE / "results.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print(f"{'case':28s} {'elements':>9s} {'np':>4s} {'t_step [s]':>11s} {'CG ref':>7s}")
    for r in rows:
        print(f"{r['case']:28s} {r['elements']:9d} {r['np']:4d} {r['t_step']:11.4f} "
              f"{r['cg_ref_potential']:7d}")
    print(f"wrote {out} ({len(rows)} cases)")


if __name__ == "__main__":
    main()
