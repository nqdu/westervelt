#!/usr/bin/env python3
"""Overlay several mesh resolutions of the reference gravity on the analytic profile.

    python3 plot_gravity_convergence.py -o out.png "ne=6:case_ne6" "ne=12:case_ne12"

Each argument is ``label:directory``; the directory holds ``DATA/prem.dat`` and
``OUTPUT_FILES/grav0.rank*.txt`` for that resolution, listed coarse to fine.

Why this and not one chart per mesh: the question is where refinement helps, and
that is a comparison, so the curves belong on shared axes. The resolutions are an
*ordered* sequence, not unrelated categories, so they are drawn in a single-hue
ordinal ramp (light = coarse, dark = fine) rather than in categorical hues; the
analytic reference takes a contrasting hue because it is a different kind of
thing, not another step of the sequence. Both ramps are validated with the
skill's validator (ordinal: monotone L, adjacent dL >= 0.06, light end clears the
surface).
"""

import argparse
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from check_gravity import mass_table, G  # noqa: E402

# Ordinal ramp, coarse -> fine. Light steps 250/400/650, dark steps 600/400/150;
# both directions validated with --ordinal against their own surface.
THEME = {
    "light": dict(surface="#fcfcfb", ink="#0b0b0b", ink2="#52514e", grid="#e3e2dd",
                  ramp=["#86b6ef", "#3987e5", "#104281"], analytic="#eb6834"),
    "dark": dict(surface="#1a1a19", ink="#ffffff", ink2="#c3c2b7", grid="#3a3a38",
                 ramp=["#184f95", "#3987e5", "#b7d3f6"], analytic="#d95926"),
}

LAYERS = [(1221.5, "ICB"), (3480.0, "CMB"), (6371.0, "surface"),
          (12742.0, "infinite element")]


def load_case(d):
    files = sorted(glob.glob(os.path.join(d, "OUTPUT_FILES", "grav0.rank*.txt")))
    if not files:
        raise SystemExit(f"no grav0.rank*.txt under {d}")
    a = np.vstack([np.loadtxt(f) for f in files])
    x, y, z = a[:, 2], a[:, 3], a[:, 4]
    gx, gy, gz = a[:, 5], a[:, 6], a[:, 7]
    r = np.sqrt(x * x + y * y + z * z)
    safe = np.maximum(r, 1e-30)
    return r, (gx * x + gy * y + gz * z) / safe


def binned_median(r, v, edges):
    idx = np.digitize(r, edges) - 1
    mid, med = [], []
    for b in range(len(edges) - 1):
        m = idx == b
        if m.sum() < 3:
            continue
        mid.append(np.sqrt(edges[b] * edges[b + 1]))
        med.append(np.median(v[m]))
    return np.array(mid), np.array(med)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cases", nargs="+", metavar="LABEL:DIR")
    ap.add_argument("-o", "--out", default="gravity_convergence.png")
    ap.add_argument("--dark", action="store_true")
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    c = THEME["dark" if args.dark else "light"]
    if len(args.cases) > len(c["ramp"]):
        raise SystemExit(f"at most {len(c['ramp'])} resolutions (the validated ramp)")

    cases = []
    for spec in args.cases:
        label, _, d = spec.partition(":")
        r, gr = load_case(d)
        cases.append((label, d, r, gr))

    # analytic reference from the first case's profile (they share the model)
    prof = np.loadtxt(os.path.join(cases[0][1], "DATA", "prem.dat"))
    order = np.argsort(prof[:, 0])
    r_prof, rho_prof = prof[order, 0], prof[order, 1]
    b = r_prof[-1]
    rmax = max(float(cc[2].max()) for cc in cases)
    r_grid, M_grid = mass_table(r_prof, rho_prof, max(rmax, b))
    g_surface = G * M_grid[-1] / b ** 2

    KM_TO_M = 1.0e3
    lo = 300.0
    edges = np.logspace(np.log10(lo), np.log10(rmax), 221)

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(9.2, 7.6), sharex=True,
        gridspec_kw=dict(height_ratios=[1.85, 1.15], hspace=0.13))
    fig.patch.set_facecolor(c["surface"])
    for ax in (ax1, ax2):
        ax.set_facecolor(c["surface"])
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.grid(True, which="major", color=c["grid"], lw=0.8, alpha=0.9)
        ax.grid(True, which="minor", color=c["grid"], lw=0.5, alpha=0.5)
        ax.set_axisbelow(True)
        for s in ax.spines.values():
            s.set_color(c["grid"])
        ax.tick_params(colors=c["ink2"], which="both")
        for lbl in ax.get_xticklabels() + ax.get_yticklabels():
            lbl.set_color(c["ink2"])
        for rr, _ in LAYERS:
            ax.axvline(rr, color=c["grid"], lw=1.0, ls=(0, (4, 3)), zorder=0)

    # analytic first, so the SEM curves sit on top of it
    r_an = np.logspace(np.log10(lo), np.log10(rmax), 700)
    m_an = np.interp(np.minimum(r_an, b), r_grid, M_grid)
    ax1.plot(r_an, G * m_an / r_an ** 2 * KM_TO_M, color=c["analytic"], lw=2.4,
             zorder=2, label="analytic  $-GM(<r)/r^2$")

    for i, (label, _, r, gr) in enumerate(cases):
        col = c["ramp"][i]
        keep = r >= lo
        m_r = np.interp(np.minimum(r, b), r_grid, M_grid)
        gr_exact = -G * m_r / np.maximum(r, 1e-30) ** 2

        rb, gm = binned_median(r[keep], np.abs(gr[keep]) * KM_TO_M, edges)
        ax1.plot(rb, gm, color=col, lw=2.0, zorder=3 + i, label=f"SEM {label}")

        rel = np.abs(gr - gr_exact) / np.maximum(np.abs(gr_exact), 1e-30)
        eb, em = binned_median(r[keep], rel[keep], edges)
        ax2.plot(eb, em, color=col, lw=2.0, zorder=3 + i, label=f"SEM {label}")

        bulk = (r > lo) & (r < b - 300.0)
        far = r > 12742.0
        print(f"{label:>6}: bulk median rel. err {np.median(rel[bulk]):.3e}"
              f"   |   far field (r > R_in) median {np.median(rel[far]):.3e}"
              f"   |   bulk {np.median(np.abs(gr[bulk] - gr_exact[bulk]) / g_surface):.3e} of g(R)")

    ax1.set_ylabel("$|g_r|$   (m s$^{-2}$)", color=c["ink"], fontsize=11)
    ax1.set_title("Reference gravity under uniform mesh refinement",
                  color=c["ink"], fontsize=13, pad=10, loc="left")
    for i, (rr, name) in enumerate(LAYERS):
        ax1.annotate(name, xy=(rr, 1.0), xycoords=("data", "axes fraction"),
                     xytext=(3, -8 - 13 * (i % 2)), textcoords="offset points",
                     ha="left", va="top", fontsize=9, color=c["ink2"], zorder=9)
    leg = ax1.legend(loc="lower left", frameon=False, fontsize=10)
    for t in leg.get_texts():
        t.set_color(c["ink2"])

    ax2.set_xlabel("radius   (km)", color=c["ink"], fontsize=11)
    ax2.set_ylabel("relative error\n$|g_{\\mathrm{SEM}} - g_{\\mathrm{exact}}|\\,/\\,|g_{\\mathrm{exact}}|$",
                   color=c["ink"], fontsize=11)
    leg2 = ax2.legend(loc="upper left", frameon=False, fontsize=10, ncol=3)
    for t in leg2.get_texts():
        t.set_color(c["ink2"])
    # lower right: the curves climb to the top right, so that corner is free
    ax2.annotate("interior error roughly halves per refinement;\n"
                 "past the infinite element it only plateaus",
                 xy=(0.985, 0.05), xycoords="axes fraction", ha="right", va="bottom",
                 fontsize=9.5, color=c["ink2"])

    fig.savefig(args.out, dpi=170, facecolor=c["surface"], bbox_inches="tight")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
