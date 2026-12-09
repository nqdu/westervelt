#!/usr/bin/env python3
"""Time per step of every weight-scan case (scan/<build>/<name>), with the
weights it was partitioned with and the METIS imbalance by those weights."""
import re, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scaling_asi"))
from collect import read_case

for build in ("cart", "curv"):
    d = HERE / "scan" / build
    if not d.exists():
        continue
    print(f"\n######## {build} ########")
    rows = []
    for c in sorted(d.iterdir()):
        try:
            r = read_case(c)
        except Exception as e:
            print(f"  {c.name:16s} unusable: {e}")
            continue
        mesh = (c / "run_mesh.log").read_text()
        w = re.search(r"partition weights: (.*)", mesh).group(1)
        rows.append((c.name, r["t_step"], r["elements"], w))
    groups = {}
    for name, t, n, w in rows:
        groups.setdefault(name.split("_")[0], []).append((name, t, n, w))
    for g, rs in groups.items():
        best = min(t for _, t, _, _ in rs)
        for name, t, n, w in rs:
            print(f"  {name:16s} {t*1e3:8.2f} ms  ({t/best-1:+6.1%} vs best)  {w}")
