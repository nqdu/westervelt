#!/usr/bin/env python3
"""Figures of the ASI scaling study, from results.csv (see collect.py).

    figures/strong_scaling.png   speedup and parallel efficiency, fixed mesh
    figures/weak_scaling.png     weak efficiency and cost per element-step
    figures/cpu_vs_gpu.png       time per step of every configuration that ran
                                 the mesh CPU and GPU have in common

Speedup and efficiency are relative to the smallest rank count that was run for
that mesh, which is not always 1: the large mesh is too slow for a single CPU
rank. The baseline is named in each legend entry.

Usage: plot_scaling.py [--dir DIR] [--csv FILE] [--fig DIR] [--label TEXT]
                       [--weak-baseline rank|node] [--ranks-per-node N]
    reads DIR/results.csv (or FILE), writes DIR/figures/ (or --fig); TEXT,
    "solver: description", replaces the default
    "xasi ... (water over solid, explicit" in the titles.

Weak baseline: "rank" (default) measures weak efficiency against one rank.
"node" measures it against one full node (N ranks, default 192 = a Trillium
CPU node), with the x axis in nodes, so that it shows the parallelization alone.
On a CPU node one rank has the node's memory bandwidth, cache and turbo clock to
itself, and the slowdown as the node fills up is a property of the hardware, not
of the decomposition. That curve is drawn in a second panel, "node saturation":
cost per element-step on one node against the ranks used.
"""
import csv
from collections import defaultdict
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
CSV = FIG = None   # --csv FILE, --fig DIR: override DIR/results.csv, DIR/figures/
LABEL = "water over solid, explicit"
WEAK_BASELINE = "rank"
RANKS_PER_NODE = 192
SOLVER = "xasi"
_a = sys.argv[1:]
while _a:
    if _a[0] == "--dir":
        HERE = Path(_a[1]).resolve()
    elif _a[0] == "--csv":
        CSV = Path(_a[1]).resolve()
    elif _a[0] == "--fig":
        FIG = Path(_a[1]).resolve()
    elif _a[0] == "--label":
        SOLVER, _, LABEL = _a[1].partition(": ")
    elif _a[0] == "--weak-baseline":
        WEAK_BASELINE = _a[1]
        if WEAK_BASELINE not in ("rank", "node"):
            sys.exit("--weak-baseline must be rank or node")
    elif _a[0] == "--ranks-per-node":
        RANKS_PER_NODE = int(_a[1])
    else:
        sys.exit(f"unknown argument {_a[0]}")
    _a = _a[2:]
CSV = CSV or HERE / "results.csv"
FIG = FIG or HERE / "figures"

SURFACE, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
# "gpu": halo exchange staged through pinned host memory (build_gpu);
# "gpuaware": device buffers handed to CUDA-aware MPI (build_gpu_aware)
BACKENDS = ("cpu", "gpu", "gpuaware")
COLOR = {"cpu": "#2a78d6", "gpu": "#eb6834", "gpuaware": "#1baf7a"}
MARKER = {"cpu": "o", "gpu": "s", "gpuaware": "D"}
UNIT = {"cpu": "MPI ranks (1 core each)", "gpu": "GPUs (1 rank each)",
        "gpuaware": "GPUs (1 rank each)"}
TITLE = {"cpu": "CPU", "gpu": "GPU, host-staged MPI", "gpuaware": "GPU, CUDA-aware MPI"}
LINESTYLE = ["-", "--", ":"]

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "font.size": 10,
    "axes.titlesize": 11, "axes.titleweight": "bold", "legend.frameon": False,
    "lines.linewidth": 2, "lines.markersize": 7,
})


def load():
    rows = []
    with open(CSV) as f:
        for r in csv.DictReader(f):
            for k in ("ne", "np", "nstep", "elements", "dof"):
                r[k] = int(r[k])
            for k in ("t_step", "t_total", "dt"):
                r[k] = float(r[k])
            rows.append(r)
    return rows


def groups(rows, study):
    """{backend: {ne: [rows sorted by np]}} for one study"""
    g = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["study"] == study:
            g[r["backend"]][r["ne"]].append(r)
    for b in g:
        for ne in g[b]:
            g[b][ne].sort(key=lambda r: r["np"])
    return g


def log2_axis(ax, ticks):
    ax.set_xscale("log", base=2)
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(t) for t in ticks])
    ax.minorticks_off()


def style(i):
    """first mesh of a backend solid/filled, later ones dashed or dotted and hollow"""
    return dict(linestyle=LINESTYLE[min(i, 2)],
                markerfacecolor=None if i == 0 else SURFACE, markeredgewidth=2)


def mesh_label(rs):
    r = rs[0]
    return f"{r['elements'] / 1e3:.0f}k elements"


def plot_strong(rows):
    g = groups(rows, "strong")
    backends = [b for b in BACKENDS if b in g]
    fig, axes = plt.subplots(2, len(backends), figsize=(max(5.6 * len(backends), 8.4), 7.6),
                             squeeze=False, sharex="col")
    for j, b in enumerate(backends):
        ax_s, ax_e = axes[0][j], axes[1][j]
        ticks = sorted({r["np"] for rs in g[b].values() for r in rs})
        # the lowest final efficiency is labelled below its point, the others above
        lowest = min(g[b], key=lambda ne: g[b][ne][0]["t_step"] * g[b][ne][0]["np"]
                     / (g[b][ne][-1]["t_step"] * g[b][ne][-1]["np"]))
        for i, ne in enumerate(sorted(g[b])):
            rs = g[b][ne]
            n = [r["np"] for r in rs]
            base = rs[0]
            speed = [base["t_step"] / r["t_step"] * base["np"] for r in rs]
            eff = [s / k for s, k in zip(speed, n)]
            lab = f"{mesh_label(rs)}, vs {base['np']} {'rank' if b == 'cpu' else 'GPU'}" \
                  + ("s" if base["np"] > 1 else "")
            kw = dict(color=COLOR[b], marker=MARKER[b], label=lab, **style(i))
            ax_s.plot(n, speed, **kw)
            ax_e.plot(n, eff, **kw)
            ax_e.annotate(f"{eff[-1]:.0%}", (n[-1], eff[-1]), textcoords="offset points",
                          xytext=(0, 9 if ne != lowest else -16), ha="center", color=INK,
                          fontsize=9)
        ax_s.plot(ticks, ticks, color=MUTED, linewidth=1, linestyle=":", label="ideal")
        ax_s.set_yscale("log", base=2)
        ax_s.set_yticks(ticks)
        ax_s.set_yticklabels([str(t) for t in ticks])
        ax_s.minorticks_off()
        log2_axis(ax_s, ticks)
        log2_axis(ax_e, ticks)
        ax_s.set_title(f"{TITLE[b]}: speedup")
        ax_s.set_ylabel("speedup")
        ax_s.legend(loc="upper left", fontsize=8.5)
        ax_e.set_title(f"{TITLE[b]}: parallel efficiency")
        ax_e.set_ylabel("efficiency")
        ax_e.set_ylim(0, 1.25)
        ax_e.axhline(1.0, color=MUTED, linewidth=1, linestyle=":")
        ax_e.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        ax_e.set_xlabel(UNIT[b])
    fig.suptitle(f"{SOLVER} strong scaling ({LABEL}, time per step after warm-up)",
                 fontsize=12, x=0.02, ha="left")
    fig.text(0.02, 0.005,
             "Explicit time stepping, no global solve: the step time is the element kernels "
             "plus the MPI halo exchange. No absorbing layer, so every element costs the same.",
             color=MUTED, fontsize=8.5, va="bottom")
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    fig.savefig(FIG / "strong_scaling.png", dpi=170)
    plt.close(fig)


def plot_weak(rows):
    g = groups(rows, "weak")
    backends = [b for b in BACKENDS if b in g]
    fig, axes = plt.subplots(2, len(backends), figsize=(max(5.6 * len(backends), 8.4), 7.2),
                             squeeze=False, sharex="col")
    for j, b in enumerate(backends):
        rs = sorted((r for per_ne in g[b].values() for r in per_ne), key=lambda r: r["np"])
        n = [r["np"] for r in rs]
        # microseconds of one rank per element and per step: the loads are only
        # matched to within a few percent (NE is an integer), so normalise
        cost = [r["t_step"] * r["np"] / r["elements"] * 1e6 for r in rs]
        eff = [cost[0] / c for c in cost]
        load = sum(r["elements"] / r["np"] for r in rs) / len(rs)
        kw = dict(color=COLOR[b], marker=MARKER[b])

        ax = axes[0][j]
        ax.plot(n, eff, **kw)
        ax.axhline(1.0, color=MUTED, linewidth=1, linestyle=":")
        ax.annotate(f"{eff[-1]:.0%}", (n[-1], eff[-1]), textcoords="offset points",
                    xytext=(0, 9), ha="center", color=INK, fontsize=9)
        ax.set_ylim(0, max(1.25, max(eff) * 1.15))
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        ax.set_ylabel("weak efficiency")
        ax.set_title(f"{TITLE[b]}: weak efficiency, ~{load / 1e3:.0f}k el. per "
                     f"{'rank' if b == 'cpu' else 'GPU'}")

        ax = axes[1][j]
        ax.plot(n, cost, **kw)
        ax.set_ylim(0, max(cost) * 1.2)
        ax.set_ylabel("µs per element-step, per " + ("rank" if b == "cpu" else "GPU"))
        ax.set_title(f"{TITLE[b]}: cost per element and step")
        for k in (0, len(rs) - 1):
            ax.annotate(f"{rs[k]['elements'] / 1e3:.0f}k el.", (n[k], cost[k]),
                        textcoords="offset points", xytext=(0, 9), ha="center",
                        color=MUTED, fontsize=8.5)
        ax.set_xlabel(UNIT[b])
        for a in axes[:, j]:
            log2_axis(a, n)
    fig.suptitle(f"{SOLVER} weak scaling ({LABEL}, time per step after warm-up)",
                 fontsize=12, x=0.02, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(FIG / "weak_scaling.png", dpi=170)
    plt.close(fig)


def plot_cpu_vs_gpu(rows):
    g = groups(rows, "strong")
    if len([b for b in BACKENDS if b in g]) < 2:
        print("cpu_vs_gpu: only one backend was run, figure skipped")
        return
    common = sorted(set.intersection(*[set(g[b]) for b in BACKENDS if b in g]))
    if not common:
        print("cpu_vs_gpu: no mesh was run on both backends, figure skipped")
        return
    ne = common[-1]
    rs = sorted([r for b in BACKENDS if b in g for r in g[b][ne]],
                key=lambda r: -r["t_step"])
    labels = [f"{r['np']} CPU rank{'s' if r['np'] > 1 else ''}" if r["backend"] == "cpu"
              else f"{r['np']} GPU{'s' if r['np'] > 1 else ''}"
              + (", CUDA-aware" if r["backend"] == "gpuaware" else ", staged")
              for r in rs]
    fig, ax = plt.subplots(figsize=(7.4, 0.42 * len(rs) + 1.6))
    y = range(len(rs))
    ax.barh(y, [r["t_step"] for r in rs], height=0.62,
            color=[COLOR[r["backend"]] for r in rs])
    ax.set_xscale("log")
    ax.set_yticks(list(y))
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    for k, r in enumerate(rs):
        ax.annotate(f"{r['t_step']:.3g} s", (r["t_step"], k), textcoords="offset points",
                    xytext=(5, 0), va="center", color=INK, fontsize=9)
    ax.set_xlim(right=max(r["t_step"] for r in rs) * 2.2)
    ax.set_xlabel("wall time per step [s], log scale")
    ax.set_title(f"{SOLVER} time per step, {mesh_label(rs)}", loc="left")
    handles = [matplotlib.patches.Patch(color=COLOR[b], label=TITLE[b])
               for b in BACKENDS if b in g]
    ax.legend(handles=handles, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "cpu_vs_gpu.png", dpi=170)
    plt.close(fig)


def plot_weak_node(rows):
    """weak efficiency against one full node, and the node saturation curve"""
    g = groups(rows, "weak")
    backends = [b for b in BACKENDS if b in g]
    rpn = RANKS_PER_NODE
    fig, axes = plt.subplots(2, len(backends), figsize=(max(5.6 * len(backends), 8.4), 7.6),
                             squeeze=False)
    for j, b in enumerate(backends):
        rs = sorted((r for per_ne in g[b].values() for r in per_ne), key=lambda r: r["np"])
        cost = {r["np"]: r["t_step"] * r["np"] / r["elements"] * 1e6 for r in rs}
        per_rank = sum(r["elements"] / r["np"] for r in rs) / len(rs)
        unit = "rank" if b == "cpu" else "GPU"
        kw = dict(color=COLOR[b], marker=MARKER[b])

        # full nodes only
        full = [r for r in rs if r["np"] >= rpn and r["np"] % rpn == 0]
        ax = axes[0][j]
        if full and full[0]["np"] == rpn:
            nodes = [r["np"] // rpn for r in full]
            eff = [cost[rpn] / cost[r["np"]] for r in full]
            ax.plot(nodes, eff, **kw)
            for n, e in zip(nodes, eff):
                ax.annotate(f"{e:.0%}", (n, e), textcoords="offset points", xytext=(0, 9),
                            ha="center", color=INK, fontsize=9)
            log2_axis(ax, nodes)
            ax.set_ylim(0, 1.25)
        else:
            ax.text(0.5, 0.5, f"no run on exactly one full node ({rpn} {unit}s)",
                    transform=ax.transAxes, ha="center", color=MUTED)
        ax.axhline(1.0, color=MUTED, linewidth=1, linestyle=":")
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        ax.set_ylabel("weak efficiency vs 1 node")
        ax.set_xlabel(f"nodes ({rpn} {unit}s each, full)")
        ax.set_title(f"{TITLE[b]}: weak scaling across nodes, ~{per_rank / 1e3:.0f}k el. per {unit}")

        # one node, filling up
        part = [r for r in rs if r["np"] <= rpn]
        ax = axes[1][j]
        n = [r["np"] for r in part]
        c = [cost[k] for k in n]
        ax.plot(n, c, **kw)
        for k in (0, len(part) - 1):
            ax.annotate(f"{c[k]:.2f} µs", (n[k], c[k]), textcoords="offset points",
                        xytext=(0, 9), ha="center", color=INK, fontsize=9)
        ax.set_ylim(0, max(c) * 1.25)
        log2_axis(ax, n)
        ax.set_ylabel(f"µs per element-step, per {unit}")
        ax.set_xlabel(f"{unit}s used on one node")
        ax.set_title(f"{TITLE[b]}: one node filling up, same load per {unit}")
    fig.suptitle(f"{SOLVER} weak scaling ({LABEL}, time per step after warm-up)",
                 fontsize=12, x=0.02, ha="left")
    fig.text(0.02, 0.005,
             "Top: against one full node, so every point runs on full nodes and only the "
             "parallelization changes.\nBottom: one node as more of its cores share memory "
             "bandwidth, cache and clock (plus any load imbalance of the partition).",
             color=MUTED, fontsize=8.5, va="bottom")
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    fig.savefig(FIG / "weak_scaling.png", dpi=170)
    plt.close(fig)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    rows = load()
    plot_strong(rows)
    if WEAK_BASELINE == "node":
        plot_weak_node(rows)
    else:
        plot_weak(rows)
    plot_cpu_vs_gpu(rows)
    print(f"figures written to {FIG}")


if __name__ == "__main__":
    main()
