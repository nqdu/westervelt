#!/usr/bin/env python3
"""Old vs new weights, from validate/<cfg>/<old|new>/<build>/<case>: time per
step, speedup of new over old, and parallel efficiency (strong: 100k vs 1 rank,
803k vs 16 ranks; weak: against one full node)."""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scaling_asi"))
from collect import read_case

CASES = [("strong_cpu_ne56_np1", None), ("strong_cpu_ne56_np192", "strong_cpu_ne56_np1"),
         ("strong_cpu_ne56_np384", "strong_cpu_ne56_np1"), ("strong_cpu_ne112_np16", None),
         ("strong_cpu_ne112_np192", "strong_cpu_ne112_np16"),
         ("strong_cpu_ne112_np384", "strong_cpu_ne112_np16"),
         ("strong_cpu_ne112_np768", "strong_cpu_ne112_np16"), ("weak_cpu_ne151_np192", None),
         ("weak_cpu_ne189_np384", "weak_cpu_ne151_np192"),
         ("weak_cpu_ne239_np768", "weak_cpu_ne151_np192")]

def load(cfg, w):
    out = {}
    for d in (HERE / "validate" / cfg / w).glob("*/*"):
        try:
            out[d.name] = read_case(d)
        except Exception as e:
            out[d.name] = e
    return out

for cfg in sorted(p.name for p in (HERE / "validate").iterdir() if p.is_dir() and p.name != "logs"):
    R = {w: load(cfg, w) for w in ("old", "new")}
    print(f"\n######## {cfg} ########")
    print(f"  {'case':24s} {'old ms':>9s} {'new ms':>9s} {'new faster':>10s}   {'eff old':>7s} {'eff new':>7s}")
    for c, base in CASES:
        row = f"  {c:24s}"
        r = {w: R[w].get(c) for w in R}
        if any(not isinstance(x, dict) for x in r.values()):
            print(row + f"  missing/failed: {r['old'] if not isinstance(r['old'], dict) else r['new']}")
            continue
        t = {w: r[w]["t_step"] for w in r}
        row += f" {t['old']*1e3:9.2f} {t['new']*1e3:9.2f} {t['old']/t['new']:9.2f}x"
        if base:
            for w in ("old", "new"):
                b = R[w].get(base)
                if isinstance(b, dict):
                    if c.startswith("weak"):
                        eff = (b["t_step"] * b["np"] / b["elements"]) / (t[w] * r[w]["np"] / r[w]["elements"])
                    else:
                        eff = b["t_step"] * b["np"] / (t[w] * r[w]["np"])
                    row += f"   {eff:6.0%}"
        print(row)
