#!/usr/bin/env python3
"""Summarise the perf data of slurm_profile.sh. Only the second half of each
run is used (the set-up -- mesh and database reads -- is at most ~30% of it).

Per case: time per step, user-mode IPC and cache-miss rate (mean over ranks),
and from perf record the share of samples in MPI/UCX libraries (waiting) vs the
element kernels. With records on every rank (current perf_wrap.sh), the kernel
time per step of every rank is set against its METIS weight and element count
(run_mesh.log), and the top functions of the slowest and the fastest rank are
listed. Older runs recorded ranks 0 and N/2 only.

    python3 analyze.py [cases-subdir]
"""
import csv, glob, os, re, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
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


def mesh_partition(d):
    """rank -> (elements, METIS weight) from the load-balance report of xmesh3D"""
    f = d / "run_mesh.log"
    if not f.exists():
        return {}
    return {int(a): (int(b), float(c)) for a, b, c in
            re.findall(r"^(\d+)\s+(\d+)\s+([\d.]+)\s+[\d.]+\s*$", f.read_text(), re.M)}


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
        recs = {int(re.search(r"record\.(\d+)\.data", f).group(1)): f
                for f in glob.glob(str(d / "perf/record.*.data"))}
        with ThreadPoolExecutor(os.cpu_count() or 8) as ex:
            res = dict(zip(sorted(recs), ex.map(record, [recs[r] for r in sorted(recs)])))
        if len(res) < np_:          # old runs: ranks 0 and N/2 only
            for r, (mpi, rows) in res.items():
                print(f"  rank {r}: {mpi:.1f}% of samples in MPI/UCX libraries; top:")
                for pct, dso, sym in rows[:8]:
                    print(f"     {pct:5.1f}%  {dso:22.22s} {sym[:90]}")
            continue
        part = mesh_partition(d)
        step = avg[-1] * 1e3
        kern = {r: step * (1 - mpi / 100) for r, (mpi, _) in res.items()}
        ks = sorted(kern, key=kern.get)
        mean = sum(kern.values()) / len(kern)
        print(f"  kernels per step over ranks: min {kern[ks[0]]:.2f}, mean {mean:.2f}, "
              f"max {kern[ks[-1]]:.2f} ms (max/mean {kern[ks[-1]]/mean:.2f}); "
              f"waiting min {step-kern[ks[-1]]:.2f}, max {step-kern[ks[0]]:.2f} ms")
        if part:
            w = {r: part[r][1] for r in kern}
            wm = sum(w.values()) / len(w)
            # how well the METIS weight predicts the kernel time
            xs = [w[r] / wm for r in kern]; ys = [kern[r] / mean for r in kern]
            mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
            sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
            sxx = sum((x - mx) ** 2 for x in xs); syy = sum((y - my) ** 2 for y in ys)
            corr = sxy / (sxx * syy) ** 0.5 if sxx > 0 and syy > 0 else float("nan")
            print(f"  METIS weight max/mean {max(xs):.3f}; correlation weight vs kernel time {corr:.2f}")
            print("    rank  elements  weight/mean  kernel ms  waiting ms")
            show = ks[:3] + ks[len(ks)//2:len(ks)//2+1] + ks[-5:] if len(ks) > 9 else ks
            for r in show:
                print(f"    {r:4d}  {part[r][0]:8d}  {w[r]/wm:11.3f}  {kern[r]:9.2f}  {step-kern[r]:10.2f}")
        for tag, r in (("slowest", ks[-1]), ("fastest", ks[0])):
            print(f"  {tag} rank {r}: top functions")
            for pct, dso, sym in res[r][1][:6]:
                print(f"     {pct:5.1f}%  {dso:22.22s} {sym[:90]}")


if __name__ == "__main__":
    main()
