#!/usr/bin/env python3
"""Figures of the GASI scaling study, from results.csv (see collect.py).

    figures/strong_scaling.png   speedup and parallel efficiency, fixed mesh
    figures/weak_scaling.png     weak efficiency, cost per element-step, and the
                                 reference CG iteration count of each mesh
    figures/cpu_vs_gpu.png       time per step of every configuration that ran
                                 the mesh CPU and GPU have in common

Speedup and efficiency are relative to the smallest rank count that was run for
that mesh, which is not always 1: the large mesh is too slow for a single CPU
rank. The baseline is named in each legend entry.
"""
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"

SURFACE, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
# "gpufix" is the GPU backend label of lib.sh (the solver after the dot-product
# fix); the pre-fix "gpu" runs are archived and not plotted
BACKENDS = ("cpu", "gpufix")
COLOR = {"cpu": "#2a78d6", "gpufix": "#eb6834"}
MARKER = {"cpu": "o", "gpufix": "s"}
UNIT = {"cpu": "MPI ranks (1 core each)", "gpufix": "GPUs (1 rank each)"}
TITLE = {"cpu": "CPU", "gpufix": "GPU (H100)"}
LINESTYLE = ["-", "--", ":"]
CG_CAP = 2000   # gravity.max_iterations in lib.sh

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
    with open(HERE / "results.csv") as f:
        for r in csv.DictReader(f):
            for k in ("ne", "np", "nstep", "elements", "dof", "cg_ref_potential"):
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
    fig, axes = plt.subplots(2, len(backends), figsize=(5.6 * len(backends), 7.6),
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
    fig.suptitle("xgasi strong scaling (PREM globe, gravity on, time per step after warm-up)",
                 fontsize=12, x=0.02, ha="left")
    fig.text(0.02, 0.005,
             "GPU: one H100 is far from saturated by the small meshes, so efficiency rises "
             "with mesh size (2.5k to 20k elements per GPU at 16 GPUs).",
             color=MUTED, fontsize=8.5, va="bottom")
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    fig.savefig(FIG / "strong_scaling.png", dpi=170)
    plt.close(fig)


def plot_weak(rows):
    g = groups(rows, "weak")
    backends = [b for b in BACKENDS if b in g]
    fig, axes = plt.subplots(3, len(backends), figsize=(5.6 * len(backends), 10.2),
                             squeeze=False, sharex="col")
    for j, b in enumerate(backends):
        rs = sorted((r for per_ne in g[b].values() for r in per_ne), key=lambda r: r["np"])
        n = [r["np"] for r in rs]
        # microseconds of one rank per element and per step
        cost = [r["t_step"] * r["np"] / r["elements"] * 1e6 for r in rs]
        eff = [cost[0] / c for c in cost]
        cg = [r["cg_ref_potential"] for r in rs]
        load = sum(r["elements"] / r["np"] for r in rs) / len(rs)
        kw = dict(color=COLOR[b], marker=MARKER[b])

        # the same cost divided by the reference CG iteration count: what the
        # efficiency would be if the per-step solve grew like the reference one
        cost_it = [c / k for c, k in zip(cost, cg)]
        eff_it = [cost_it[0] / c for c in cost_it]

        ax = axes[0][j]
        ax.plot(n, eff, label="measured", **kw)
        ax.plot(n, eff_it, color=COLOR[b], marker=MARKER[b], linestyle="--",
                markerfacecolor=SURFACE, markeredgewidth=2,
                label="per CG iteration (proxy, see note)")
        ax.annotate(f"{eff_it[-1]:.0%}", (n[-1], eff_it[-1]), textcoords="offset points",
                    xytext=(0, 9), ha="center", color=INK, fontsize=9)
        ax.legend(loc="lower left", fontsize=8.5)
        ax.axhline(1.0, color=MUTED, linewidth=1, linestyle=":")
        ax.annotate(f"{eff[-1]:.0%}", (n[-1], eff[-1]), textcoords="offset points",
                    xytext=(0, 9), ha="center", color=INK, fontsize=9)
        ax.set_ylim(0, max(1.25, max(eff + eff_it) * 1.15))
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        ax.set_ylabel("weak efficiency")
        ax.set_title(f"{TITLE[b]}: weak eff., ~{load / 1e3:.0f}k el. per "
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

        ax = axes[2][j]
        ax.plot(n, cg, color=MUTED, marker=MARKER[b])
        capped = [(k, c) for k, c in zip(n, cg) if c >= CG_CAP]
        if capped:
            ax.plot([k for k, _ in capped], [c for _, c in capped], linestyle="none",
                    marker=MARKER[b], color=MUTED, markerfacecolor=SURFACE, markeredgewidth=2)
            ax.text(0.98, 0.94, "hollow: stopped at the 2000 cap", transform=ax.transAxes,
                    ha="right", va="top", color=MUTED, fontsize=8.5)
        ax.set_ylim(0, max(cg) * 1.2)
        ax.set_ylabel("CG iterations")
        ax.set_title("reference Poisson solve (xfwd_grav0) on the same mesh")
        ax.set_xlabel(UNIT[b])
        for a in axes[:, j]:
            log2_axis(a, n)
    fig.suptitle("xgasi weak scaling (PREM globe, gravity on, time per step after warm-up)",
                 fontsize=12, x=0.02, ha="left")
    fig.text(0.02, 0.005,
             "Every step holds a global Poisson CG solve whose iteration count xgasi does not print; "
             "the bottom row is the proxy.\nA rising count makes the measured cost rise "
             "independently of parallel efficiency; the dashed curve divides it out.\n"
             "Hollow markers in the bottom row: the reference solve stopped at max_iterations = 2000 "
             "unconverged, so the dashed curve is too low there.", color=MUTED, fontsize=8.5, va="bottom")
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    fig.savefig(FIG / "weak_scaling.png", dpi=170)
    plt.close(fig)


def plot_cpu_vs_gpu(rows):
    g = groups(rows, "strong")
    common = sorted(set.intersection(*[set(g[b]) for b in BACKENDS if b in g]))
    if not common:
        print("cpu_vs_gpu: no mesh was run on both backends, figure skipped")
        return
    ne = common[-1]
    rs = sorted([r for b in BACKENDS if b in g for r in g[b][ne]],
                key=lambda r: -r["t_step"])
    labels = [f"{r['np']} CPU rank{'s' if r['np'] > 1 else ''}" if r["backend"] == "cpu"
              else f"{r['np']} GPU{'s' if r['np'] > 1 else ''}"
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
    ax.set_title(f"xgasi time per step, {mesh_label(rs)}", loc="left")
    handles = [matplotlib.patches.Patch(color=COLOR[b], label=TITLE[b])
               for b in BACKENDS if b in g]
    ax.legend(handles=handles, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "cpu_vs_gpu.png", dpi=170)
    plt.close(fig)


def main():
    FIG.mkdir(exist_ok=True)
    rows = load()
    plot_strong(rows)
    plot_weak(rows)
    plot_cpu_vs_gpu(rows)
    print(f"figures written to {FIG}")


if __name__ == "__main__":
    main()
