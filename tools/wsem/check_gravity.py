#!/usr/bin/env python3
"""Validate xfwd_grav0's reference g against the 1-D radial model.

Shared by EXAMPLES/global_infinite_gravity and benchmarks/regression_prem_cube:
both build the same globe, so they get the same checker. It is run from the case
directory and reads DATA/ and OUTPUT_FILES/ relative to the working directory.

The model is built from DATA/prem.dat (columns r rho vp vs) with a
finite vacuum buffer and an infinite-element cap. For a spherically symmetric
model the exact gravity is the radial integral

    g_r(r) = -G*M(<r)/r^2,   M(<r) = int_0^r 4 pi r'^2 rho(r') dr',

which this script evaluates from the same tabulated profile. It reads
OUTPUT_FILES/grav0.rank*.txt (columns
``ielem igll x y z gx gy gz phi Htrace p0``).

The bulk (solid + fluid) region is asserted: the median and p90 test the
solver, while the tail is dominated by the straight-sided hex seam nodes of the
linear cubed sphere, where the element-wise gradient is not unique (mesh
geometry, not a solver error). The exterior bands are printed for information.
"""

import glob
import os
import sys

import numpy as np

G = 6.67430e-11
MARGIN = 300.0        # stay clear of the faceted inner/outer surfaces
DTOL_P50, DTOL_P90 = 0.05, 0.35
GTTOL_P50, GTTOL_P90 = 0.05, 0.35
# reference pressure p0 (Elasto_Gravity.pdf Eqs. 82-88), relative to p0(centre)
PTOL_P50, PTOL_P90 = 0.05, 0.35
# Tail bounds. A solve that breaks down leaves the medians intact and wrecks a
# thin set of nodes, so p50/p90 alone report OK on a badly wrong field: the
# NP=4 CG divergence gave p50 4.6e-4 (healthy) with max 5.4e-1 for g and 2.0 for
# p0. Healthy runs sit at 6.3e-3 and 9.9e-3, independent of rank count.
DTOL_MAX, PTOL_MAX = 0.05, 0.05

# inner radius of the infinite layer (km); run.sh exports the value it used.
# PROFILE likewise overrides the 1-D model, DATA/prem.dat by default.
R_IN = float(os.environ.get("R_IN", 12742.0))


def load_profile(path="DATA/prem.dat"):
    d = np.loadtxt(path)
    r, rho = d[:, 0], d[:, 1]
    order = np.argsort(r, kind="stable")   # a jump is two rows at one radius, below first
    return r[order], rho[order]


def mass_table(r_prof, rho_prof, r_max, n=20000):
    """Tabulate M(<r) = int 4 pi r'^2 rho(r') dr' on a fine grid up to r_max.

    The model is vacuum beyond the tabulated profile, so the density is zeroed
    there (otherwise np.interp would clamp the surface density and inflate the
    total mass).
    """
    r_grid = np.linspace(r_prof[0], r_max, n)
    rho_grid = np.interp(r_grid, r_prof, rho_prof)
    rho_grid = np.where(r_grid > r_prof[-1], 0.0, rho_grid)
    integrand = 4.0 * np.pi * r_grid * r_grid * rho_grid
    dr = np.diff(r_grid)
    M_grid = np.concatenate([[0.0],
                             np.cumsum(0.5 * (integrand[1:] + integrand[:-1]) * dr)])
    return r_grid, M_grid


def main():
    r_prof, rho_prof = load_profile(os.environ.get("PROFILE", "DATA/prem.dat"))
    a, b = r_prof[0], r_prof[-1]

    files = sorted(glob.glob("OUTPUT_FILES/grav0.rank*.txt"))
    if not files:
        raise SystemExit("no grav0.rank*.txt found; run ./run.sh first")
    d = np.vstack([np.loadtxt(f) for f in files])

    x, y, z = d[:, 2], d[:, 3], d[:, 4]
    gx, gy, gz = d[:, 5], d[:, 6], d[:, 7]
    r = np.sqrt(x * x + y * y + z * z)
    safe = np.maximum(r, 1e-30)
    gr = (gx * x + gy * y + gz * z) / safe

    r_grid, M_grid = mass_table(r_prof, rho_prof, max(float(r.max()), b))
    mtot = M_grid[-1]
    g_ref = G * mtot / b**2

    # exact radial g: inside the model M(<r), outside M_tot
    m_r = np.interp(np.minimum(r, b), r_grid, M_grid)
    gr_exact = -G * m_r / safe**2

    def band(lo, hi):
        m = (r > lo) & (r < hi)
        if not np.any(m):
            return None
        e = np.abs(gr[m] - gr_exact[m]) / g_ref
        return m.sum(), np.percentile(e, [50, 90, 100])

    mask = (r > a + MARGIN) & (r < b - MARGIN)
    if not np.any(mask):
        raise SystemExit("no bulk points to check")

    err = np.abs(gr[mask] - gr_exact[mask]) / g_ref
    gt = np.sqrt(np.maximum(gx**2 + gy**2 + gz**2 - gr**2, 0.0)) / g_ref

    e50, e90, e99, emax = np.percentile(err, [50, 90, 99, 100])
    t50, t90, t99, tmax = np.percentile(gt[mask], [50, 90, 99, 100])
    print(f"checked {mask.sum()} bulk points of {len(r)}")
    print(f"radial error / g(b)   [p50 p90 p99 max] = "
          f"{e50:.3e} {e90:.3e} {e99:.3e} {emax:.3e}")
    print(f"tangential / g(b)     [p50 p90 p99 max] = "
          f"{t50:.3e} {t90:.3e} {t99:.3e} {tmax:.3e}")

    # exterior: finite vacuum buffer and the infinite-element cap (informational)
    for name, lo, hi in [("buffer", b + MARGIN, R_IN),
                         ("infinite", R_IN, float(r.max()))]:
        res = band(lo, hi)
        if res is not None:
            n, (p50, p90, pmax) = res
            print(f"exterior {name:8s} (r in [{lo:.0f}, {hi:.0f}]) n={n}: "
                  f"radial err p50={p50:.3e} p90={p90:.3e} max={pmax:.3e}")

    # ---- reference pressure p0 (Elasto_Gravity.pdf Section 5.2) --------------
    # For a spherically symmetric reference, Eq. 86's constrained projection and
    # the exact fluid balance of Eq. 82 both reduce to dp0/dr = rho g_r with
    # p0 = 0 on the pressure-free surface r = b, i.e.
    #     p0(r) = int_r^b rho(r') G M(<r') / r'^2 dr'.
    p0 = d[:, 10]
    rho_grid = np.interp(r_grid, r_prof, rho_prof)
    rho_grid = np.where(r_grid > b, 0.0, rho_grid)
    integ = rho_grid * G * M_grid / np.maximum(r_grid, 1e-30) ** 2
    dr = r_grid[1] - r_grid[0]
    # cumulative from the surface inwards, p0(b) = 0
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (integ[1:] + integ[:-1]) * dr)])
    p0_exact_grid = cum[-1] - cum          # int_r^b, zero at r >= b
    p0_exact_grid = np.where(r_grid > b, 0.0, p0_exact_grid)
    p0_exact = np.interp(r, r_grid, p0_exact_grid)
    p_ref = p0_exact_grid[0]               # central pressure, the natural scale

    pmask = (r > a + MARGIN) & (r < b - MARGIN)
    perr = np.abs(p0[pmask] - p0_exact[pmask]) / p_ref
    q50, q90, q99, qmax = np.percentile(perr, [50, 90, 99, 100])
    print(f"p0 error / p0(centre) [p50 p90 p99 max] = "
          f"{q50:.3e} {q90:.3e} {q99:.3e} {qmax:.3e}")
    vac = r > b + MARGIN
    if np.any(vac):
        print(f"p0 in the vacuum      max|p0|/p0(centre) = "
              f"{np.abs(p0[vac]).max() / p_ref:.3e}")

    ok = True
    if q50 > PTOL_P50 or q90 > PTOL_P90:
        print(f"FAIL: p0 error p50>{PTOL_P50} or p90>{PTOL_P90}")
        ok = False
    if qmax > PTOL_MAX:
        print(f"FAIL: p0 error max={qmax:.3e} > {PTOL_MAX}")
        ok = False
    if e50 > DTOL_P50 or e90 > DTOL_P90:
        print(f"FAIL: radial error p50>{DTOL_P50} or p90>{DTOL_P90}")
        ok = False
    if emax > DTOL_MAX:
        print(f"FAIL: radial error max={emax:.3e} > {DTOL_MAX}")
        ok = False
    if t50 > GTTOL_P50 or t90 > GTTOL_P90:
        print(f"FAIL: tangential leakage p50>{GTTOL_P50} or p90>{GTTOL_P90}")
        ok = False
    print("gravity_reference_check: OK" if ok else "gravity_reference_check: FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
