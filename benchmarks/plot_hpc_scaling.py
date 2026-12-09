#!/usr/bin/env python3
"""Strong and weak scaling figures in the usual HPC form, and the README tables.

Reads results.csv (from scaling_asi/collect.py) of the Trillium CPU studies:
    scaling_asi/trillium_cpu   (xasi, water over solid)
    scaling_el/trillium_cpu    (xfwd_el, uniform solid)
    scaling_ac/trillium_cpu    (xfwd_ac, uniform water)
and writes, into each study's figures/:
    strong_time.png        time per step vs cores, log-log, ideal = 1/N
    strong_speedup.png     speedup vs cores, log-log, ideal = N
    strong_efficiency.png  parallel efficiency vs cores
    weak_time.png          time per step (scaled to 10k elements per core) vs cores
    weak_efficiency.png    weak efficiency vs cores, against 1 core and 1 node
    weak_efficiency_nodes.png  weak efficiency vs nodes, against 1 full node
and the same with all three solvers into scaling_asi/trillium_cpu/figures/compare_*.png.
With --tables, prints the markdown tables of the READMEs.

    python3 plot_hpc_scaling.py [--tables]
"""
import csv, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator

HERE = Path(__file__).resolve().parent
CORES_PER_NODE = 192
EL_PER_CORE = 1e4
SOLVERS = [   # name, directory, color (categorical slots 1-3, fixed order), marker
    ("ASI (xasi)", HERE / "scaling_asi/trillium_cpu", "#257de0", "o"),
    ("elastic (xfwd_el)", HERE / "scaling_el/trillium_cpu", "#f47230", "s"),
    ("acoustic (xfwd_ac)", HERE / "scaling_ac/trillium_cpu", "#00b894", "^"),
]
MESHES = [  # ne, label, baseline cores, line style
    (56, "100k elements", 1, "-"),
    (112, "803k elements", 16, "--"),
]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "text.color": TEXT,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "lines.linewidth": 2, "lines.markersize": 6.5, "legend.frameon": False,
    "savefig.dpi": 160, "figure.dpi": 100,
})


def load(d):
    rows = {}
    for r in csv.DictReader(open(d / "results.csv")):
        if r["study"] in ("strong", "weak"):
            rows[(r["study"], int(r["ne"]), int(r["np"]))] = (float(r["t_step"]), int(r["elements"]))
    return rows


def strong(rows, ne, base):
    pts = sorted((np_, t) for (s, n, np_), (t, _) in rows.items() if s == "strong" and n == ne)
    tb = dict(pts)[base]
    return [(np_, t * 1e3, tb * base / t, tb * base / (t * np_)) for np_, t in pts]


def weak(rows):
    pts = sorted((np_, t, e) for (s, _, np_), (t, e) in rows.items() if s == "weak")
    # cost per element-step per core, scaled to exactly 10k elements per core
    cost = {np_: t / (e / np_) for np_, t, e in pts}
    out = []
    for np_, t, e in pts:
        e1 = cost[1] / cost[np_]
        en = cost[CORES_PER_NODE] / cost[np_] if np_ >= CORES_PER_NODE else None
        out.append((np_, t * 1e3, cost[np_] * EL_PER_CORE * 1e3, e1, en, e / np_))
    return out


def cores_axis(ax, xs):
    ax.set_xscale("log", base=2)
    allx = sorted(set(xs))
    ticks = [t for t in allx if t not in (96, 128)]     # labelled; 96, 128 as minor ticks
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(FixedFormatter([str(t) for t in ticks]))
    ax.xaxis.set_minor_locator(FixedLocator([t for t in allx if t in (96, 128)]))
    ax.xaxis.set_minor_formatter(FixedFormatter([]))
    ticks = allx
    ax.set_xlabel("cores (MPI ranks, 1 per core)")
    lo, hi = min(ticks), max(ticks)
    ax.set_xlim(lo / 1.25, hi * 1.25)
    for n in (CORES_PER_NODE, 2 * CORES_PER_NODE, 4 * CORES_PER_NODE):
        if lo < n <= hi:
            ax.axvline(n, color=TEXT2, lw=0.8, ls=":", zorder=0)
            ax.text(n, 0.99, f"{n // CORES_PER_NODE} node{'s' if n > CORES_PER_NODE else ''} ",
                    transform=ax.get_xaxis_transform(), va="top", ha="right", rotation=90,
                    fontsize=8, color=TEXT2)


def log_y(ax, lo, hi):
    ax.set_yscale("log")
    ax.set_ylim(lo, hi)


def finish(fig, ax, title, path, legend=True):
    ax.set_title(title, loc="left", fontsize=11)
    if legend:
        ax.legend(fontsize=8.5, loc="best")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    print("wrote", path.relative_to(HERE))


def plot_strong(series, out, title):
    """series: list of (label, color, marker, ls, pts)"""
    xs = [p[0] for *_, pts in series for p in pts]
    # time per step, ideal 1/N from each baseline
    fig, ax = plt.subplots(figsize=(7.0, 4.8))
    for lab, c, m, ls, pts in series:
        ax.plot([p[0] for p in pts], [p[1] for p in pts], ls=ls, marker=m, color=c, label=lab)
        n0, t0 = pts[0][0], pts[0][1]
        ax.plot([n0, pts[-1][0]], [t0, t0 * n0 / pts[-1][0]], color=c, lw=1, ls=":", alpha=0.8)
    ax.plot([], [], color=TEXT2, lw=1, ls=":", label="ideal (1/N)")
    cores_axis(ax, xs); ax.set_yscale("log"); ax.set_ylabel("time per step (ms)")
    lo, hi = ax.get_ylim(); ax.set_ylim(lo, hi * 3)       # room for the node labels
    finish(fig, ax, f"{title}: strong scaling, time per step", out / "strong_time.png")
    # speedup against the baseline core count, ideal = N / N0
    fig, ax = plt.subplots(figsize=(7.0, 4.8))
    for lab, c, m, ls, pts in series:
        n0 = pts[0][0]
        ax.plot([p[0] for p in pts], [p[2] / n0 for p in pts], ls=ls, marker=m, color=c, label=f"{lab} (vs {n0} core{'s' if n0 > 1 else ''})")
    lo, hi = min(xs), max(xs)
    ax.plot([lo, hi], [1, hi / lo], color=TEXT2, lw=1, ls=":", label="ideal")
    for lab, c, m, ls, pts in series:   # ideal for later baselines
        n0 = pts[0][0]
        if n0 != lo:
            ax.plot([n0, pts[-1][0]], [1, pts[-1][0] / n0], color=TEXT2, lw=1, ls=":")
    cores_axis(ax, xs); ax.set_yscale("log", base=2)
    ys = sorted({2 ** k for k in range(0, 11)})
    ax.yaxis.set_major_locator(FixedLocator(ys)); ax.yaxis.set_major_formatter(FixedFormatter([str(y) for y in ys]))
    ax.yaxis.set_minor_locator(NullLocator()); ax.set_ylim(0.8, hi / lo * 1.3)
    ax.set_ylabel("speedup (vs baseline core count)")
    finish(fig, ax, f"{title}: strong scaling, speedup", out / "strong_speedup.png")
    # efficiency
    fig, ax = plt.subplots(figsize=(7.0, 4.8))
    for lab, c, m, ls, pts in series:
        ax.plot([p[0] for p in pts], [100 * p[3] for p in pts], ls=ls, marker=m, color=c, label=lab)
    ax.axhline(100, color=TEXT2, lw=1, ls=":")
    cores_axis(ax, xs); ax.set_ylim(0, 115); ax.set_ylabel("parallel efficiency (%)")
    finish(fig, ax, f"{title}: strong scaling, parallel efficiency", out / "strong_efficiency.png")


def plot_weak(series, out, title):
    """series: list of (label, color, marker, pts)"""
    xs = [p[0] for *_, pts in series for p in pts]
    fig, ax = plt.subplots(figsize=(7.0, 4.8))
    for lab, c, m, pts in series:
        ax.plot([p[0] for p in pts], [p[2] for p in pts], marker=m, color=c, label=lab)
        ax.axhline(pts[0][2], color=c, lw=1, ls=":", alpha=0.8)
    ax.plot([], [], color=TEXT2, lw=1, ls=":", label="ideal (time on 1 core)")
    top = max(p[2] for *_, pts in series for p in pts)
    cores_axis(ax, xs); ax.set_ylim(0, top * 1.3)
    ax.set_ylabel("time per step (ms), 10k elements per core")
    finish(fig, ax, f"{title}: weak scaling, time per step", out / "weak_time.png")
    fig, ax = plt.subplots(figsize=(7.0, 4.8))
    for lab, c, m, pts in series:
        ax.plot([p[0] for p in pts], [100 * p[3] for p in pts], marker=m, color=c, label=f"{lab}, vs 1 core")
        nd = [p for p in pts if p[4] is not None]
        ax.plot([p[0] for p in nd], [100 * p[4] for p in nd], marker=m, color=c, ls="--",
                mfc="white", label=f"{lab}, vs 1 node")
    ax.axhline(100, color=TEXT2, lw=1, ls=":")
    cores_axis(ax, xs); ax.set_ylim(0, 115); ax.set_ylabel("weak efficiency (%)")
    finish(fig, ax, f"{title}: weak scaling, efficiency", out / "weak_efficiency.png")
    # across nodes only, against one full node
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    for lab, c, m, pts in series:
        nd = [p for p in pts if p[4] is not None]
        ax.plot([p[0] // CORES_PER_NODE for p in nd], [100 * p[4] for p in nd], marker=m, color=c, label=lab)
    ax.axhline(100, color=TEXT2, lw=1, ls=":", label="ideal")
    ax.set_xscale("log", base=2)
    nodes = sorted({p[0] // CORES_PER_NODE for *_, pts in series for p in pts if p[4] is not None})
    ax.xaxis.set_major_locator(FixedLocator(nodes))
    ax.xaxis.set_major_formatter(FixedFormatter([f"{n}\n({n * CORES_PER_NODE})" for n in nodes]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlim(nodes[0] / 1.3, nodes[-1] * 1.3)
    ax.set_xlabel("nodes (cores)"); ax.set_ylim(80, 110)
    ax.set_ylabel("weak efficiency vs 1 node (%)")
    finish(fig, ax, f"{title}: weak scaling across nodes", out / "weak_efficiency_nodes.png")


def tables(name, rows):
    print(f"\n### {name}\n")
    for ne, lab, base, _ in MESHES:
        print(f"Strong scaling, {lab} (baseline {base} core{'s' if base > 1 else ''}):\n")
        print("| cores | nodes | time per step (ms) | speedup | efficiency |\n|---|---|---|---|---|")
        for np_, t, sp, ef in strong(rows, ne, base):
            print(f"| {np_} | {max(1, np_ // CORES_PER_NODE) if np_ >= CORES_PER_NODE else '<1'} | {t:.3g} | {sp:.1f} | {100 * ef:.0f}% |")
        print()
    print("Weak scaling, ~10k elements per core:\n")
    print("| cores | nodes | elements | time per step (ms) | us per element-step per core | efficiency vs 1 core | vs 1 node |\n|---|---|---|---|---|---|---|")
    for np_, t, tn, e1, en, epc in weak(rows):
        print(f"| {np_} | {np_ // CORES_PER_NODE if np_ >= CORES_PER_NODE else '<1'} | {epc * np_:,.0f} | {t:.3g} | "
              f"{tn / EL_PER_CORE * 1e3:.2f} | {100 * e1:.0f}% | {'' if en is None else f'{100 * en:.0f}%'} |")


def main():
    data = {name: load(d) for name, d, *_ in SOLVERS}
    if "--tables" in sys.argv:
        for name, *_ in SOLVERS:
            tables(name, data[name])
        return
    for name, d, c, m in SOLVERS:
        out = d / "figures"; out.mkdir(exist_ok=True)
        # one solver: color = mesh (slots 1, 2), marker as well
        ser = [(lab, col, mk, ls, strong(data[name], ne, base))
               for (ne, lab, base, ls), col, mk in zip(MESHES, ("#257de0", "#f47230"), ("o", "s"))]
        plot_strong(ser, out, name)
        plot_weak([("~10k elements per core", "#257de0", "o", weak(data[name]))], out, name)
    out = SOLVERS[0][1] / "figures"
    tmp = out / "_cmp"; tmp.mkdir(exist_ok=True)
    ser = [(f"{name}, {lab}", c, m, ls, strong(data[name], ne, base))
           for ne, lab, base, ls in MESHES for name, _, c, m in SOLVERS]
    plot_strong(ser, tmp, "All solvers")
    plot_weak([(name, c, m, weak(data[name])) for name, _, c, m in SOLVERS], tmp, "All solvers")
    for f in tmp.iterdir():
        f.rename(out / f"compare_{f.name}")
    tmp.rmdir()


if __name__ == "__main__":
    main()
