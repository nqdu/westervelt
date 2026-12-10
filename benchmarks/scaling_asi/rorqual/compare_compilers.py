"""CPU builds on Rorqual side by side: GCC as built, GCC with FTZ/DAZ preloaded,
Intel icpx -O3 (FTZ/DAZ on by default) and icpx -fp-model=precise (FTZ off).
Reads benchmarks/scaling_{asi,el,ac}/rorqual-cpu{,-ftz,-intel,-intel-precise}/results.csv
(written by collect.py --dir ...) and prints ms per step and parallel efficiency.
Strong efficiency is against the smallest rank count; weak compares the cost
per element per rank with the one-rank run.
Usage: python3 rorqual/compare_compilers.py"""
import csv
import os

os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
BUILDS = [("rorqual-cpu", "GCC"), ("rorqual-cpu-ftz", "GCC+FTZ"),
          ("rorqual-cpu-intel", "Intel -O3"), ("rorqual-cpu-intel-precise", "Intel precise")]


def load(f):
    return {r["case"]: r for r in csv.DictReader(open(f))} if os.path.exists(f) else {}


def eff(study, b, r):
    nb, n = int(b["np"]), int(r["np"])
    tb, t = float(b["t_step"]), float(r["t_step"])
    if study == "strong":
        return tb * nb / (t * n)
    return (tb * nb / float(b["elements"])) / (t * n / float(r["elements"]))


for p, name in [("asi", "ASI"), ("el", "elastic"), ("ac", "acoustic")]:
    data = [load(f"scaling_{p}/{d}/results.csv") for d, _ in BUILDS]
    print(f"\n=== {name}  (ms per step, efficiency)")
    for study, ne, label in [("strong", "64", "strong, 147k elements"),
                             ("weak", None, "weak, ~20k elements/rank"),
                             ("strong", "128", "strong, 1.18M elements")]:
        rows = sorted([r for r in data[0].values() if r["case"].startswith(study)
                       and (ne is None or r["ne"] == ne)], key=lambda r: int(r["np"]))
        if not rows:
            continue
        print(f"  {label}\n    ranks |" + "|".join(f"{lbl:^16}" for _, lbl in BUILDS))
        base = [d.get(rows[0]["case"]) for d in data]
        for r in rows:
            cells = []
            for d, b in zip(data, base):
                x = d.get(r["case"])
                cells.append(f" {float(x['t_step'])*1e3:8.1f} {eff(study, b, x)*100:4.0f}% "
                             if x and b else f"{'':16}")
            print(f"    {r['np']:>5} |" + "|".join(cells))
