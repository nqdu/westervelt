#!/usr/bin/env python3
"""Per-rank kernel time (perf record on every rank) against the rank's solid and
fluid element counts, estimated from its METIS weight (solid 1.6, fluid 1.0 in
the report of run_mesh.log, discon factor ignored): least-squares cost per
element type, and the residual by socket.   python3 ranks_fit.py [cases-subdir]"""
import re, sys
from pathlib import Path
import numpy as np
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import record, mesh_partition, HERE

for d in sorted((HERE / (sys.argv[1] if len(sys.argv) > 1 else "cases")).glob("prof_*"),
                key=lambda d: int(re.search(r"np(\d+)", d.name).group(1))):
    np_ = int(re.search(r"np(\d+)", d.name).group(1))
    if np_ < 8:
        continue
    step = float(re.findall(r"each step is (\S+) seconds", (d / "run_asi.log").read_text())[-1]) * 1e3
    files = [d / f"perf/record.{r}.data" for r in range(np_)]
    with ThreadPoolExecutor(32) as ex:
        mpi = [m for m, _ in ex.map(lambda f: record(str(f)), files)]
    kern = np.array([step * (1 - m / 100) for m in mpi])
    part = mesh_partition(d)
    n = np.array([part[r][0] for r in range(np_)], float)
    w = np.array([part[r][1] for r in range(np_)], float)
    s = np.clip((w - n) / 0.6, 0, n); f = n - s
    A = np.c_[s, f]
    c, *_ = np.linalg.lstsq(A, kern, rcond=None)
    res = kern - A @ c
    print(f"{d.name}: step {step:.2f} ms; kernel = {c[0]*1e3:.2f} us x solid + {c[1]*1e3:.2f} us x fluid "
          f"(ratio {c[0]/c[1]:.2f}), rms residual {np.sqrt((res**2).mean()):.2f} ms")
    solid_rank = s / n > 0.9; fluid_rank = f / n > 0.9
    print(f"   pure-solid ranks {solid_rank.sum()}: {kern[solid_rank].mean() if solid_rank.any() else 0:.2f} ms;"
          f" pure-fluid ranks {fluid_rank.sum()}: {kern[fluid_rank].mean() if fluid_rank.any() else 0:.2f} ms;"
          f" mixed {(~solid_rank & ~fluid_rank).sum()}: {kern[~solid_rank & ~fluid_rank].mean() if (~solid_rank & ~fluid_rank).any() else 0:.2f} ms")
    if np_ >= 64:
        g = 8   # one chiplet (CCD) = 8 consecutive cores = 8 consecutive ranks when packed
        print("   by chiplet (8 ranks): solid share, mean kernel ms, mean residual ms")
        print("   " + "  ".join(f"{i}:{s[i*g:(i+1)*g].sum()/n[i*g:(i+1)*g].sum():.2f}/{kern[i*g:(i+1)*g].mean():.1f}/{res[i*g:(i+1)*g].mean():+.1f}" for i in range(np_ // g)))
