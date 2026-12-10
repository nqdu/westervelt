#!/usr/bin/env python3
"""Print the strong and weak scaling tables of the Rorqual campaign.

Reads benchmarks/scaling_{asi,el,ac}/rorqual-{cpu,gpu}/results.csv (collect.py
--dir) and prints, per study and backend, time per step (ms, after warm-up) and
parallel efficiency. Strong efficiency is against the smallest rank count run
on that mesh; weak efficiency compares the cost per element-step with the one-rank run
(t1/n1) / (t/n x np). The GPU tables put the staged and the CUDA-aware run of
each case side by side.

  python3 rorqual/tables.py [--md] [asi el ac]
"""
import argparse
import csv
from pathlib import Path

BENCH = Path(__file__).resolve().parents[2]
NAMES = {"asi": "ASI (water over solid, xasi)", "el": "elastic (xfwd_el)",
         "ac": "acoustic (xfwd_ac)"}


def load(path):
    if not path.exists():
        return []
    with open(path) as f:
        return [r for r in csv.DictReader(f)]


def series(rows, backend, study):
    """{ne or 'weak': {np: row}} for one backend and study."""
    out = {}
    for r in rows:
        if r["backend"] != backend or r["study"] != study:
            continue
        key = int(r["ne"]) if study == "strong" else "weak"
        out.setdefault(key, {})[int(r["np"])] = r
    return out


def eff(study, base, r):
    nb, n = int(base["np"]), int(r["np"])
    tb, t = float(base["t_step"]), float(r["t_step"])
    if study == "strong":
        return tb * nb / (t * n)
    eb, e = float(base["elements"]), float(r["elements"])
    return (tb / eb * nb) / (t / e * n)


def table(title, header, lines, md):
    print(f"\n{title}")
    if md:
        print("| " + " | ".join(header) + " |")
        print("|" + "---|" * len(header))
        for l in lines:
            print("| " + " | ".join(l) + " |")
    else:
        w = [max(len(h), *(len(l[i]) for l in lines)) for i, h in enumerate(header)]
        print("  " + "  ".join(h.rjust(w[i]) for i, h in enumerate(header)))
        for l in lines:
            print("  " + "  ".join(c.rjust(w[i]) for i, c in enumerate(l)))


def mesh(r):
    e = int(r["elements"])
    return f"{e/1e6:.2f}M" if e >= 1e6 else f"{e/1e3:.0f}k"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("studies", nargs="*", default=["asi", "el", "ac"])
    ap.add_argument("--md", action="store_true", help="markdown tables")
    a = ap.parse_args()
    for p in a.studies:
        print(f"\n{'=' * 70}\n{NAMES[p]}\n{'=' * 70}")
        cpu = load(BENCH / f"scaling_{p}" / "rorqual-cpu" / "results.csv")
        gpu = load(BENCH / f"scaling_{p}" / "rorqual-gpu" / "results.csv")
        for study in ("strong", "weak"):
            for key, pts in sorted(series(cpu, "cpu", study).items()):
                nps = sorted(pts)
                base = pts[nps[0]]
                lines = [[str(n), mesh(pts[n]), f"{float(pts[n]['t_step'])*1e3:.2f}",
                          f"{eff(study, base, pts[n])*100:.0f}%"] for n in nps]
                what = f"{mesh(base)} elements" if study == "strong" else "~20k elements per rank"
                table(f"CPU {study}, {what} (cores of one node)",
                      ["ranks", "mesh", "ms/step", "efficiency"], lines, a.md)
            st = series(gpu, "gpu", study)
            aw = series(gpu, "gpuaware", study)
            for key in sorted(set(st) | set(aw)):
                ps, pa = st.get(key, {}), aw.get(key, {})
                nps = sorted(set(ps) | set(pa))
                bs = ps.get(min(ps)) if ps else None
                ba = pa.get(min(pa)) if pa else None
                lines = []
                for n in nps:
                    r = ps.get(n) or pa.get(n)
                    row = [str(n), str(-(-n // 4)), mesh(r)]
                    for pts, b in ((ps, bs), (pa, ba)):
                        if n in pts:
                            row += [f"{float(pts[n]['t_step'])*1e3:.3f}", f"{eff(study, b, pts[n])*100:.0f}%"]
                        else:
                            row += ["-", "-"]
                    lines.append(row)
                any_r = (bs or ba)
                what = f"{mesh(any_r)} elements" if study == "strong" else "~500k elements per GPU"
                table(f"GPU {study}, {what}",
                      ["GPUs", "nodes", "mesh", "staged ms", "staged eff", "aware ms", "aware eff"],
                      lines, a.md)


if __name__ == "__main__":
    main()
