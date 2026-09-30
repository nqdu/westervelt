#!/usr/bin/env python3
"""Plot the computed reference gravity against the analytic radial profile.

Run from a case directory (EXAMPLES/global_infinite_gravity or
benchmarks/regression_prem_cube), after ``xfwd_grav0`` has written
``OUTPUT_FILES/grav0.rank*.txt``:

    python3 ../../tools/wsem/plot_gravity.py [-o gravity_check.png] [--dark]

The analytic reference is the same one ``check_gravity.py`` asserts against:
for a spherically symmetric model, g_r(r) = -G M(<r) / r^2.

Two panels rather than one with two y-axes: |g| and the relative error are
different measures on different scales, and a dual-axis chart invites reading a
crossing point that means nothing.

The SEM field carries ~6.5e5 points, most of them at the same radius, so
plotting them raw would be an unreadable smear that also hides the spread. Each
panel bins by radius and draws the median with a 5-95 percentile band: the band
IS the result at that radius, not decoration.
"""

import argparse
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from check_gravity import load_profile, mass_table, G  # noqa: E402

# Palette: slots 1 and 2 of the reference categorical theme, validated for the
# chart surface with scripts/validate_palette.js (all six checks PASS, worst
# adjacent CVD dE 24.7 protan). Light and dark are separately stepped, not flipped.
THEME = {
    "light": dict(surface="#fcfcfb", ink="#0b0b0b", ink2="#52514e", grid="#e3e2dd",
                  computed="#2a78d6", analytic="#eb6834"),
    "dark": dict(surface="#1a1a19", ink="#ffffff", ink2="#c3c2b7", grid="#3a3a38",
                 computed="#3987e5", analytic="#d95926"),
}

# Radii worth marking. The last two sit close together on a log axis, so the
# labels alternate height rather than overprinting each other.
LAYERS = [(1221.5, "ICB"), (3480.0, "CMB"), (6371.0, "surface"),
          (12742.0, "infinite element")]


def radial_bins(r, lo, hi, n=220):
    """Log-spaced bin edges, so the interior and the far field both get resolved."""
    return np.logspace(np.log10(lo), np.log10(hi), n + 1)


def binned(r, v, edges):
    """Median and 5/95 percentiles of v in each radius bin; empty bins dropped."""
    idx = np.digitize(r, edges) - 1
    mid, med, lo, hi = [], [], [], []
    for b in range(len(edges) - 1):
        m = idx == b
        if m.sum() < 3:
            continue
        mid.append(np.sqrt(edges[b] * edges[b + 1]))
        p5, p50, p95 = np.percentile(v[m], [5, 50, 95])
        med.append(p50)
        lo.append(p5)
        hi.append(p95)
    return (np.array(mid), np.array(med), np.array(lo), np.array(hi))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-o", "--out", default="gravity_check.png")
    ap.add_argument("--dark", action="store_true", help="render the dark-mode steps")
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    c = THEME["dark" if args.dark else "light"]

    files = sorted(glob.glob("OUTPUT_FILES/grav0.rank*.txt"))
    if not files:
        raise SystemExit("no OUTPUT_FILES/grav0.rank*.txt; run xfwd_grav0 first")
    d = np.vstack([np.loadtxt(f) for f in files])

    x, y, z = d[:, 2], d[:, 3], d[:, 4]
    gx, gy, gz = d[:, 5], d[:, 6], d[:, 7]
    r = np.sqrt(x * x + y * y + z * z)
    safe = np.maximum(r, 1e-30)
    gr = (gx * x + gy * y + gz * z) / safe          # km/s^2, inward (negative)

    r_prof, rho_prof = load_profile()
    b = r_prof[-1]
    r_grid, M_grid = mass_table(r_prof, rho_prof, max(float(r.max()), b))
    m_r = np.interp(np.minimum(r, b), r_grid, M_grid)
    gr_exact = -G * m_r / safe ** 2
    g_surface = G * M_grid[-1] / b ** 2

    KM_TO_M = 1.0e3                                  # km/s^2 -> m/s^2
    lo, hi = 300.0, float(r.max())
    edges = radial_bins(r, lo, hi)
    keep = r >= lo

    rb, gmed, glo, ghi = binned(r[keep], np.abs(gr[keep]) * KM_TO_M, edges)
    err = np.abs(gr - gr_exact) / g_surface                  # what check_gravity.py asserts
    rel = np.abs(gr - gr_exact) / np.maximum(np.abs(gr_exact), 1e-30)  # error at this radius
    eb, emed, elo, ehi = binned(r[keep], rel[keep], edges)

    # analytic curve sampled on the same support
    r_an = np.logspace(np.log10(lo), np.log10(hi), 600)
    m_an = np.interp(np.minimum(r_an, b), r_grid, M_grid)
    g_an = G * m_an / r_an ** 2 * KM_TO_M

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(9.2, 7.4), sharex=True,
        gridspec_kw=dict(height_ratios=[2.05, 1.0], hspace=0.13))
    fig.patch.set_facecolor(c["surface"])

    for ax in (ax1, ax2):
        ax.set_facecolor(c["surface"])
        ax.set_xscale("log")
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
        ax.axvline(float(r.max()), color=c["grid"], lw=1.0, ls=(0, (1, 3)), zorder=0)

    # ---- panel 1: the field itself -----------------------------------------
    ax1.fill_between(rb, glo, ghi, color=c["computed"], alpha=0.22, lw=0,
                     zorder=2, label="SEM, 5-95 percentile")
    ax1.plot(r_an, g_an, color=c["analytic"], lw=2.0, zorder=3,
             label="analytic  $-GM(<r)/r^2$")
    ax1.plot(rb, gmed, color=c["computed"], lw=2.0, zorder=4,
             label="SEM, median")
    ax1.set_yscale("log")
    ax1.set_ylabel("$|g_r|$   (m s$^{-2}$)", color=c["ink"], fontsize=11)
    ax1.set_title("Reference gravity: spectral-element solution vs. analytic PREM profile",
                  color=c["ink"], fontsize=13, pad=10, loc="left")

    # inside the axes, so they cannot collide with the title; alternating height
    # keeps "surface" and "infinite element" apart on the log axis
    for i, (rr, name) in enumerate(LAYERS):
        ax1.annotate(name, xy=(rr, 1.0), xycoords=("data", "axes fraction"),
                     xytext=(3, -8 - 13 * (i % 2)), textcoords="offset points",
                     ha="left", va="top", fontsize=9, color=c["ink2"], zorder=5)
    ax1.annotate("far-field  $\\phi=0$", xy=(float(r.max()), 1.0),
                 xycoords=("data", "axes fraction"),
                 xytext=(-3, -8), textcoords="offset points",
                 ha="right", va="top", fontsize=9, color=c["ink2"], zorder=5)

    leg = ax1.legend(loc="lower left", frameon=False, fontsize=10)
    for t in leg.get_texts():
        t.set_color(c["ink2"])

    # ---- panel 2: how far apart they are ------------------------------------
    # Normalised by the LOCAL |g|, not by surface gravity. Dividing by g(R)
    # everywhere -- which is what the pass/fail check does -- makes the far field
    # look excellent when the top panel plainly shows the two curves parting: at
    # r = 2e5 km, |g| is ~1e-3 of its surface value, so an error that is 4e-4 of
    # g(R) is tens of percent of the field actually there.
    ax2.fill_between(eb, elo, ehi, color=c["computed"], alpha=0.20, lw=0, zorder=2,
                     label="5-95 percentile")
    ax2.plot(eb, emed, color=c["computed"], lw=2.0, zorder=3, label="median")
    ax2.set_yscale("log")
    ax2.set_xlabel("radius   (km)", color=c["ink"], fontsize=11)
    ax2.set_ylabel("relative error\n$|g_{\\mathrm{SEM}} - g_{\\mathrm{exact}}|\\,/\\,|g_{\\mathrm{exact}}|$",
                   color=c["ink"], fontsize=11)
    leg2 = ax2.legend(loc="upper left", frameon=False, fontsize=10, ncol=2)
    for t in leg2.get_texts():
        t.set_color(c["ink2"])

    bulk = (r > 300.0) & (r < b - 300.0)
    ax2.annotate(
        f"bulk (r < R): median {np.median(rel[bulk]):.1e} relative"
        f"   ·   {np.median(err[bulk]):.1e} of $g(R)$",
        xy=(0.99, 0.08), xycoords="axes fraction", ha="right",
        fontsize=9.5, color=c["ink2"])

    fig.savefig(args.out, dpi=170, facecolor=c["surface"], bbox_inches="tight")
    print(f"wrote {args.out}  ({len(r)} points, r = {r.min():.0f}-{r.max():.0f} km)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
