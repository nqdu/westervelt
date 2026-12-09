#!/usr/bin/env python3
"""Summarise the perf data of slurm_profile.sh. Only the second half of each
run is used (the set-up -- mesh and database reads -- is at most ~30% of it).

Per case: time per step, user-mode IPC and cache-miss rate (mean over ranks,
and the slowest rank), and from perf record on ranks 0 and N/2 the share of
samples in MPI/UCX libraries vs the element kernels, plus the top functions.
"""
import csv, glob, re, subprocess, sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
MPI_DSO = re.compile(r"libmpi|libopen-pal|libopen-rte|mca_|libuc[pts]|libucm|libpmix|libfabric|libpsm")


def stat_rank(f):
    rows = defaultdict(dict)
    for line in open(f):
        if line.startswith("#") or not line.strip():
            continue
        p = line.split(",")
        if len(p) < 4 or not p[3]:
            continue
        try:
            rows[float(p[0])][p[3].split(":")[0]] = float(p[1])
        except ValueError:
            pass
    ts = sorted(rows)
    keep = [t for t in ts[:-1] if t > ts[-1] / 2]   # 2nd half, drop the partial last
    tot = defaultdict(float)
    for t in keep:
        for k, v in rows[t].items():
            tot[k] += v
    return tot, len(keep)


def record(f):
    out = subprocess.run(["perf", "report", "-i", f, "--time", "50%-100%", "--stdio",
                          "--sort", "dso,sym", "--percent-limit", "0.5"],
                         capture_output=True, text=True).stdout
    mpi, rows = 0.0, []
    for line in out.splitlines():
        m = re.match(r"\s*([\d.]+)%\s+(\S+)\s+\[.\]\s+(.*)", line)
        if m:
            pct, dso, sym = float(m.group(1)), m.group(2), m.group(3)
            rows.append((pct, dso, sym))
            if MPI_DSO.search(dso):
                mpi += pct
    return mpi, rows


def main():
    for d in sorted((HERE / (sys.argv[1] if len(sys.argv) > 1 else "cases")).glob("prof_*"), key=lambda d: int(re.search(r"np(\d+)", d.name).group(1))):
        log = (d / "run_asi.log").read_text()
        avg = [float(x) for x in re.findall(r"each step is (\S+) seconds", log)]
        nel = int(re.search(r"elemnts in total: (\d+)", log).group(1))
        np_ = int(re.search(r"np(\d+)", d.name).group(1))
        ipc, miss, util = [], [], []
        for f in sorted(glob.glob(str(d / "perf/stat.*.csv"))):
            t, n = stat_rank(f)
            if n == 0 or not t.get("cycles"):
                continue
            ipc.append(t["instructions"] / t["cycles"])
            miss.append(t["cache-misses"] / t["cache-references"])
            util.append(t["task-clock"] / (1000.0 * n))
            ghz = t["cycles"] / (t["task-clock"] * 1e6)
        print(f"\n=== {d.name}: {nel} el, {np_} ranks, {avg[-1]*1e3:.2f} ms/step, "
              f"{avg[-1]*np_/nel*1e6:.2f} us/el-step")
        print(f"  IPC mean {sum(ipc)/len(ipc):.2f} (min {min(ipc):.2f}, max {max(ipc):.2f}); "
              f"cache-miss/ref mean {sum(miss)/len(miss):.1%}; CPU busy {sum(util)/len(util):.0%}; "
              f"user clock ~{ghz:.2f} GHz (last rank)")
        for f in sorted(glob.glob(str(d / "perf/record.*.data"))):
            mpi, rows = record(f)
            print(f"  {Path(f).name}: {mpi:.1f}% of samples in MPI/UCX libraries; top:")
            for pct, dso, sym in rows[:8]:
                print(f"     {pct:5.1f}%  {dso:22.22s} {sym[:90]}")


if __name__ == "__main__":
    main()
