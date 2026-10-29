#!/usr/bin/env python3
"""Compare xgasi's seismograms with SPECFEM3D_GLOBE's REF_SEIS.

Usage: benchmark.py [--ref REF_SEIS] [--out benchmark.png] [case ...]

A case is a directory out_<case>/ written by benchmarks/slurm_point_force_gpu.sh
(default: "full"). The first case is the one judged against the reference; any
further ones are drawn and tabulated beside it, which is how the size of the
gravity and rotation terms is put next to the misfit.

The solver records Cartesian displacement in km. It is rotated to east, north
and up with the station frames prepare.py wrote to DATA/stations.json -- the
same frames SPECFEM3D_GLOBE uses -- and converted to metres. Both codes start
at t = -1.5 hdur with the same time step, so the samples line up one to one.

Per trace, against the reference r and with s the trace compared:

    misfit   ||s - r|| / ||r||, over the whole record
    corr     zero-lag correlation coefficient
    shift    lag of the correlation maximum, s (positive: s is late)
    amp      max|s| / max|r|

A trace is only judged where the reference has a signal: components whose peak
is below 1e-3 of the station's largest component are reported as "null" (their
content is numerical noise in both codes), and so are stations the waves have
not reached by the end of the record.
"""

import argparse
import json
import os
import sys

import h5py
import numpy as np

COMPONENTS = ("E", "N", "Z")
NULL_LEVEL = 1.0e-3


def load_run(case):
    """{station: (time, array[3, nt] of E, N, Z in metres)}"""
    with open("DATA/stations.json") as f:
        stations = json.load(f)
    out = {}
    with h5py.File(os.path.join(f"out_{case}", "seismograms_el.h5"), "r") as h:
        t0 = float(h.attrs["header/t0"][0])
        dt = float(h.attrs["header/delta"][0])
        for name, s in stations.items():
            xyz = np.stack([np.asarray(h[f"{name}.BH{c}.semd"][:, 0], dtype=np.float64)
                            for c in "XYZ"])
            frame = np.array([s["east"], s["north"], s["up"]])
            out[name] = (t0 + dt * np.arange(xyz.shape[1]), 1000.0 * frame @ xyz)
    return out


def load_reference(ref_dir, names):
    out = {}
    for name in names:
        cols = [np.loadtxt(os.path.join(ref_dir, f"{name}.MX{c}.sem.ascii"))
                for c in COMPONENTS]
        out[name] = (cols[0][:, 0], np.stack([c[:, 1] for c in cols]))
    return out


def metrics(s, r, dt):
    n = min(len(s), len(r))
    s, r = s[:n], r[:n]
    nr = np.linalg.norm(r)
    misfit = np.linalg.norm(s - r) / nr
    corr = float(s @ r / (np.linalg.norm(s) * nr)) if np.linalg.norm(s) > 0 else 0.0
    cc = np.correlate(s, r, mode="full")
    shift = (int(np.argmax(cc)) - (n - 1)) * dt
    return misfit, corr, shift, np.abs(s).max() / np.abs(r).max()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cases", nargs="*", default=["full"])
    ap.add_argument("--ref", default="REF_SEIS")
    ap.add_argument("--out", default="benchmark.png")
    args = ap.parse_args()

    runs = {c: load_run(c) for c in args.cases}
    names = list(runs[args.cases[0]])
    ref = load_reference(args.ref, names)

    # order stations by distance from the source, the first one in receivers.in
    # at distance zero being X0
    with open("DATA/stations.json") as f:
        st = json.load(f)
    src = np.array(st["DB.X0"]["xyz"])
    dist = {n: np.degrees(np.arccos(np.clip(
        np.dot(st[n]["xyz"], src) / np.linalg.norm(st[n]["xyz"]) / np.linalg.norm(src),
        -1, 1))) for n in names}
    names.sort(key=lambda n: dist[n])

    print(f"reference: {args.ref}; cases: {', '.join(args.cases)}")
    print(f"{'station':<11}{'dist':>6} {'comp':<5}{'ref peak (m)':>13}  "
          + "  ".join(f"{c + ': misfit  corr shift(s)   amp':>36}" for c in args.cases))
    worst = 0.0
    for name in names:
        t_ref, r = ref[name]
        dt = t_ref[1] - t_ref[0]
        peak = np.abs(r).max()
        for ic, comp in enumerate(COMPONENTS):
            row = f"{name:<11}{dist[name]:6.2f} {comp:<5}{np.abs(r[ic]).max():13.3e}  "
            if peak == 0.0 or np.abs(r[ic]).max() < NULL_LEVEL * peak:
                print(row + "null component")
                continue
            cells = []
            for c in args.cases:
                t, s = runs[c][name]
                if abs(t[0] - t_ref[0]) > 1e-3 or abs((t[1] - t[0]) - dt) > 1e-6:
                    sys.exit(f"time axes differ: run starts {t[0]}, dt {t[1]-t[0]}; "
                             f"reference starts {t_ref[0]}, dt {dt}")
                m = metrics(s[ic], r[ic], dt)
                cells.append(f"{m[0]:14.3f}{m[1]:7.3f}{m[2]:8.2f}{m[3]:7.3f}")
                if c == args.cases[0]:
                    worst = max(worst, m[0])
            print(row + "  ".join(cells))
    print(f"\nlargest misfit of '{args.cases[0]}' over the judged traces: {worst:.3f}")

    plot(args, names, dist, ref, runs)


def plot(args, names, dist, ref, runs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # reference in ink, runs in the categorical slots, each with its own dash
    # so that identity never rests on colour alone
    ink, muted, surface = "#1f1f1d", "#6b6a63", "#fcfcfb"
    series = [("#2a78d6", (0, (5, 2))), ("#eb6834", (0, (1.5, 1.5))),
              ("#1baf7a", (0, (6, 2, 1.5, 2)))]

    fig, axes = plt.subplots(len(names), 3, figsize=(13, 1.55 * len(names) + 1.2),
                             sharex=True, squeeze=False, facecolor=surface)
    for i, name in enumerate(names):
        t_ref, r = ref[name]
        for ic, comp in enumerate(COMPONENTS):
            ax = axes[i][ic]
            ax.set_facecolor(surface)
            ax.plot(t_ref, r[ic], color=ink, lw=2.0, label="SPECFEM3D_GLOBE REF_SEIS")
            for (color, dash), c in zip(series, args.cases):
                t, s = runs[c][name]
                ax.plot(t, s[ic], color=color, lw=1.4, ls=dash, label=f"xgasi, {c}")
            ax.axhline(0.0, color=muted, lw=0.5, alpha=0.5, zorder=0)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color(muted)
            ax.tick_params(colors=muted, labelsize=7)
            ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
            ax.yaxis.get_offset_text().set(size=7, color=muted)
            if ic == 0:
                ax.set_ylabel(f"{name}\n{dist[name]:.1f}°", color=ink, fontsize=8,
                              rotation=0, ha="right", va="center")
            if i == 0:
                ax.set_title({"E": "east", "N": "north", "Z": "up"}[comp],
                             color=ink, fontsize=9)
            if i == len(names) - 1:
                ax.set_xlabel("time (s)", color=ink, fontsize=8)
    handles, labels = axes[0][0].get_legend_handles_labels()
    # title, then the legend on its own line below it, then the panels
    top = 1.0 - 0.9 / fig.get_figheight()
    fig.suptitle("point_force: displacement (m), stations ordered by distance from the source",
                 y=1.0 - 0.12 / fig.get_figheight(), va="top", fontsize=10, color=ink)
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False,
               bbox_to_anchor=(0.5, 1.0 - 0.38 / fig.get_figheight()),
               fontsize=9, labelcolor=ink)
    fig.tight_layout(rect=(0, 0, 1, top))
    fig.savefig(args.out, dpi=130, facecolor=surface)
    print(f"figure written to {args.out}")


if __name__ == "__main__":
    main()
