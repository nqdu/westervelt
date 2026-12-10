#!/usr/bin/env python3
"""Where the CPU parallel efficiency of xasi goes, from the Rorqual round-2 runs.

    python3 rorqual/analyze_profile.py [--asbuilt cases_r2] [--ftz profile_r2]

Inputs (see slurm_cpu.sh, slurm_profile_cpu.sh):
  <asbuilt>/{strong,weak}_cpu_*   as built, MPI timer preloaded
  <ftz>/{strong,weak}_cpu_*       same with FTZ/DAZ preloaded (diagnostic)
  <ftz>/tp_{asbuilt,ftz}_k<K>/c*  K independent 1-rank copies of the 20k case

For each case the step time t is split with mpi_prof.txt (per rank, steady
state window) into
  compute  mean over ranks of the time outside MPI
  imbal    max - mean of that time (the slowest rank sets the pace)
  mpi      the rest of the step, t - max compute, which for the slowest rank is
           the halo transfer and synchronisation it cannot avoid
and the throughput test gives the node-sharing slowdown with no MPI at all.
"""
import argparse
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from collect import read_case, WARMUP  # noqa: E402


def per_rank(d):
    p = d / "mpi_prof.txt"
    if not p.exists():
        return None
    rows = [list(map(float, l.split())) for l in p.read_text().splitlines()
            if l.strip() and not l.startswith("#")]
    rows = [r for r in rows if r[1] > 0.0]
    return rows or None


def split(d, t_step):
    """(compute_mean, imbalance, mpi) in seconds per step, from mpi_prof.txt"""
    rows = per_rank(d)
    if rows is None:            # np = 1: all compute
        return t_step, 0.0, 0.0
    frac = [r[7] / r[1] for r in rows]     # compute share of each rank's window
    cmean = t_step * sum(frac) / len(frac)
    cmax = t_step * max(frac)
    return cmean, cmax - cmean, t_step - cmax


def load(root, study):
    out = {}
    root = Path(root)
    if not root.exists():
        return out
    for d in sorted(root.glob(f"{study}_cpu_*")):
        try:
            r = read_case(d)
        except (OSError, ValueError, KeyError) as e:
            print(f"   skip {d.name}: {e}")
            continue
        r["split"] = split(d, r["t_step"])
        key = r["ne"] if study == "strong" else 0     # weak: one series over meshes
        out.setdefault(key, {})[r["np"]] = r
    return out


def tp_step(log, nstep=500):
    """steady-state step time of one throughput copy (NSTEP of slurm_profile_cpu.sh)"""
    text = log.read_text()
    m = re.findall(r"time elapsed = (\S+)", text)
    a = re.findall(r"average running time for each step is (\S+) seconds", text)
    if not m or len(a) != 2:
        return None
    return (float(m[-1]) - WARMUP * float(a[0])) / (nstep - WARMUP)


def throughput(root):
    """{tag: {K: (mean, max) per-copy step time}}"""
    res = {}
    for top in sorted(Path(root).glob("tp_*_k*")):
        m = re.match(r"tp_(\w+)_k(\d+)$", top.name)
        if not m:
            continue
        ts = [tp_step(l) for l in top.glob("c*/run_asi.log")]
        ts = [t for t in ts if t is not None]
        k = int(m.group(2))
        if len(ts) != k:
            print(f"   {top.name}: {len(ts)}/{k} copies finished")
        if ts:
            res.setdefault(m.group(1), {})[k] = (sum(ts) / len(ts), max(ts))
    return res


def table_scaling(title, series, baseline_np=None):
    print(f"\n### {title}")
    print(f"{'np':>4s} {'t_step ms':>10s} {'eff':>6s} {'compute':>9s} {'imbal':>8s} "
          f"{'mpi':>8s} {'mpi%':>6s}")
    nps = sorted(series)
    b = baseline_np or nps[0]
    tb = series[b]["t_step"]
    for np_ in nps:
        r = series[np_]
        c, i, m = r["split"]
        eff = tb * b / (r["t_step"] * np_) if title.startswith("strong") else tb / r["t_step"]
        print(f"{np_:4d} {1e3*r['t_step']:10.2f} {eff:6.1%} {1e3*c:9.2f} {1e3*i:8.2f} "
              f"{1e3*m:8.2f} {m/r['t_step']:6.1%}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--asbuilt", default=str(HERE.parent / "cases_r2"))
    ap.add_argument("--ftz", default=str(HERE.parent / "profile_r2"))
    a = ap.parse_args()

    for label, root in (("as built", a.asbuilt), ("FTZ/DAZ", a.ftz)):
        for study in ("strong", "weak"):
            for ne, series in sorted(load(root, study).items()):
                name = f"{study}, {label}" + (f", ne={ne}" if study == "strong" else "")
                table_scaling(name, series)

    tp = throughput(a.ftz)
    if tp:
        print("\n### throughput: K independent 1-rank copies (20k elements each), no MPI")
        print(f"{'K':>4s} " + " ".join(f"{t + ' ms':>14s} {'slow':>6s}" for t in sorted(tp)))
        ks = sorted(set().union(*[set(v) for v in tp.values()]))
        for k in ks:
            cells = []
            for tag in sorted(tp):
                if k in tp[tag] and 1 in tp[tag]:
                    mean, mx = tp[tag][k]
                    cells.append(f"{1e3*mean:8.2f}/{1e3*mx:5.1f} {mean/tp[tag][1][0]:6.2f}")
                else:
                    cells.append(f"{'':>14s} {'':>6s}")
            print(f"{k:4d} " + " ".join(cells))


if __name__ == "__main__":
    main()
