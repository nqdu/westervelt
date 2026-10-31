#!/usr/bin/env python3
"""Physics checks for the typhoon_cart run.

    python3 check_typhoon.py                     # check OUTPUT_FILES
    python3 check_typhoon.py --compare DIR       # + compare against another run

What is actually being tested, in order of how much it would hurt to get wrong:

A. **the prescribed load arrives**. The water column is 4 km against an acoustic
   wavelength of ~58 km at the forcing frequency, so it is hydrostatic: the
   hydrophone 200 m below the sea surface must read the pressure the boundary
   files prescribe there. This is the end-to-end test of the whole chain --
   mesh.h5 face ordering, the BC_FIELD byte layout, the Pa -> GPa scaling and
   the sign of ``chi..``. It passes to well under a percent.

B. **the response is the right size**. A low-pressure centre lifts the ground
   (the inverted barometer). For a uniform pressure ``p`` over a disc of radius
   ``a`` on an elastic half space the centre deflection is
   ``2 p a (1 - nu^2) / E``, which for -85 hPa over 40 km of PREM crust is about
   9 mm; the seafloor under the storm must be within a factor of a few of that,
   and must move UP.

C. **the coast is not a seam**. The station 10 km inland (Neumann-loaded solid)
   and the one 10 km offshore (Dirichlet-loaded fluid over the same crust) are
   20 km apart across the acoustic-elastic coupling surface, so their vertical
   displacements must be comparable. This is what catches a sign or unit error
   that hits only one of the two boundary conditions.

D. **the horizontal motion points at the low** -- ``ux`` reverses sign across
   the storm centre.

E. **nothing is growing**. Attenuation inside a C-PML is the classic slow
   instability here, which is why the Q taper exists.

Note on the pressure sign: ``XX.*.BXP.semp`` carries ``+chi..``, while the
snapshot field named "pressure" carries ``-chi..``
(``AcousticSolver::assemble_global_field``). The physical pressure is ``-chi..``
-- with ``u = grad(chi)/rho`` the potential obeys ``p = -rho psi.. = -chi..`` --
so the seismogram channel is the negative of the pressure. This script converts
with ``P_FROM_SEISMO`` below rather than silently assuming either convention.
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "wind_field"))
import typhoon_setup as ts                 # noqa: E402
from holland_model import micro_seis_hpa   # noqa: E402

#: the BXP channel is +chi.., the physical pressure is -chi.. (see the docstring)
P_FROM_SEISMO = -1.0

KM_TO_MM = 1.0e6


class Checks:
    def __init__(self):
        self.failed = []

    def report(self, name, ok, detail):
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")
        if not ok:
            self.failed.append(name)

    def done(self):
        if self.failed:
            print(f"\ncheck_typhoon: FAILED ({', '.join(self.failed)})")
            return 1
        print("\ncheck_typhoon: OK")
        return 0


def load(outdir):
    import h5py
    el = h5py.File(os.path.join(outdir, "seismograms_el.h5"), "r")
    ac = h5py.File(os.path.join(outdir, "seismograms_ac.h5"), "r")
    return el, ac


def trace(handle, name):
    return np.asarray(handle[name][:]).ravel().astype(float)


def displacement(el, station, frames):
    """(nt, 3) displacement at a station, in the chunk frame: xi, eta, radial.

    On the Cartesian case the frame is the identity, so the columns are just
    ux, uy, uz; on a spherical one they are the chunk's own axes, which is what
    makes the thresholds below mean the same thing in both.
    """
    u = np.stack([trace(el, f"XX.{station}.BH{c}.semd") for c in "XYZ"], axis=-1)
    return u @ frames[station].T


def station_frames(cube_cfg):
    return {name: ts.local_frame(x, y, z, cube_cfg)
            for _, name, x, y, z in ts.STATIONS}


def analytic_hpa(x_km, t_s):
    x = np.atleast_1d(np.asarray(x_km, dtype=float))
    y = np.zeros_like(x)
    return (micro_seis_hpa(x, y, t_s, **ts.STORM) * ts.load_taper(x, y))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--outdir", default="OUTPUT_FILES")
    ap.add_argument("--compare", default=None,
                    help="another OUTPUT_FILES to diff against (CPU vs GPU)")
    ap.add_argument("--rtol-compare", type=float, default=1.0e-2,
                    help="tolerance at the reference time; the "
                         "end-of-run drift is reported, not checked")
    args = ap.parse_args()

    nstep, dt = ts.read_time_stepping()
    t_end = (nstep - 1) * dt
    el, ac = load(args.outdir)
    c = Checks()

    cube_cfg = ts.read_config().get("cube2sph") or {}
    cube_cfg = cube_cfg if cube_cfg.get("enabled") else None
    frames = station_frames(cube_cfg)

    print(f"check_typhoon: {args.outdir}, nstep = {nstep}, dt = {dt} s, "
          f"T = {nstep * dt:.0f} s, "
          f"{'spherical -- components rotated into the chunk frame' if cube_cfg else 'cartesian'}")

    # ---- finite -----------------------------------------------------------
    bad = [k for h in (el, ac) for k in h
           if k.endswith(("semd", "semp")) and not np.isfinite(h[k][:]).all()]
    c.report("finite", not bad, f"{len(bad)} non-finite trace(s)")

    # ---- A. the prescribed load arrives -----------------------------------
    # HYD080S sits 200 m below the sea surface, directly under the storm centre,
    # where the Holland profile is flat -- so the hydrostatic argument is clean.
    #
    # Sampled at 1.5 * t_grow, not at the end of the run: by then the cyclone is
    # at full intensity (the smoothstep saturates at t_grow) while the run has
    # not yet accumulated much round-off. That matters because chi.. is the
    # second time derivative and by far the least smooth field here -- two runs
    # of the same case that start out bit-identical drift to ~10% in it over
    # 100 s in a float build, so the last sample measures the drift rather than
    # the boundary condition. See "CPU vs GPU" in README.md.
    it_ref = min(nstep - 1, int(round(1.5 * ts.STORM["t_grow_s"] / dt)))
    t_ref = it_ref * dt
    p_num = trace(ac, "XX.HYD080S.BXP.semp")[it_ref] * P_FROM_SEISMO
    p_num_hpa = p_num / ts.PA_TO_CODE / 100.0
    p_ref_hpa = float(analytic_hpa(ts.STORM["x0_km"], t_ref)[0])
    rel = abs(p_num_hpa - p_ref_hpa) / abs(p_ref_hpa)
    c.report("A prescribed pressure reaches the water", rel < 0.02,
             f"HYD080S {p_num_hpa:+.3f} hPa vs prescribed {p_ref_hpa:+.3f} hPa "
             f"at t = {t_ref:.0f} s ({rel * 100:.2f}%)")

    # ---- B. inverted-barometer amplitude ----------------------------------
    uz_obs = displacement(el, "OBS080", frames)[-1, 2] * KM_TO_MM
    # 2 p a (1 - nu^2) / E for PREM upper crust (rho 2.6, vp 5.8, vs 3.2)
    rho, vp, vs = 2600.0, 5800.0, 3200.0
    mu = rho * vs ** 2
    lam = rho * vp ** 2 - 2 * mu
    nu = lam / (2 * (lam + mu))
    E = mu * (3 * lam + 2 * mu) / (lam + mu)
    p_pa = abs(p_ref_hpa) * 100.0
    a_m = ts.STORM["rmax_km"] * 1000.0
    uz_ref = 2 * p_pa * a_m * (1 - nu ** 2) / E * 1000.0        # m -> mm
    ratio = uz_obs / uz_ref
    c.report("B seafloor uplift under the storm", uz_obs > 0 and 0.2 < ratio < 5.0,
             f"OBS080 uz = {uz_obs:+.3f} mm, half-space estimate "
             f"{uz_ref:.3f} mm (ratio {ratio:.2f})")

    # ---- C. the coast is not a seam ---------------------------------------
    uz_land = displacement(el, "LAND010", frames)[-1, 2] * KM_TO_MM
    uz_sea = displacement(el, "OBS010", frames)[-1, 2] * KM_TO_MM
    ratio = uz_land / uz_sea if uz_sea else np.inf
    c.report("C displacement continuous across the coast",
             uz_land > 0 and uz_sea > 0 and 0.5 < ratio < 2.0,
             f"LAND010 {uz_land:+.3f} mm, OBS010 {uz_sea:+.3f} mm "
             f"(ratio {ratio:.2f})")

    # decay away from the storm, on both the land and the ocean profile
    land = [displacement(el, f"LAND{n}", frames)[-1, 2]
            for n in ("010", "030", "070", "110", "150")]
    sea = [displacement(el, f"OBS{n}", frames)[-1, 2]
           for n in ("080", "120", "150")]
    c.report("C uz decays away from the storm",
             all(np.diff(land) < 0) and all(np.diff(sea) < 0),
             f"land {np.array(land) * KM_TO_MM} mm, "
             f"seaward of the centre {np.array(sea) * KM_TO_MM} mm")

    # ---- D. horizontal motion points at the low ---------------------------
    ux_in = displacement(el, "OBS040", frames)[-1, 0]
    ux_out = displacement(el, "OBS120", frames)[-1, 0]
    c.report("D u_xi reverses across the storm centre", ux_in < 0 < ux_out,
             f"OBS040 {ux_in * KM_TO_MM:+.4f} mm, "
             f"OBS120 {ux_out * KM_TO_MM:+.4f} mm")

    # ---- E. nothing is growing --------------------------------------------
    worst = ("", 0.0)
    # rms growth is frame independent for a single component, so the raw
    # channels are fine here
    for handle, names in ((el, ("XX.OBS080.BHZ.semd", "XX.LAND030.BHZ.semd")),
                          (ac, ("XX.HYD080.BXP.semp",))):
        for name in names:
            y = trace(handle, name)
            q = len(y) // 4
            r3 = np.sqrt((y[2 * q:3 * q] ** 2).mean())
            r4 = np.sqrt((y[3 * q:] ** 2).mean())
            g = r4 / r3 if r3 else np.inf
            if g > worst[1]:
                worst = (name, g)
    c.report("E no growth in the last quarter", worst[1] < 1.15,
             f"worst rms growth {worst[1]:.4f} at {worst[0]} (limit 1.15)")

    # ---- optional: compare two runs ---------------------------------------
    # Two runs of this case that differ only in reduction order -- CPU vs GPU, or
    # one rank count vs another -- start out bit-identical and then drift apart,
    # smoothly, by many orders of magnitude: at OBS080 the elastic uz difference
    # goes 1.9e-19 (t=0.2 s) -> 2.6e-8 (10 s) -> 3.4e-3 (100 s) of peak. That is
    # ordinary round-off amplification in a float build, not a defect -- a wrong
    # index or sign would be O(1) from the first sample -- but it does mean a
    # single end-of-run tolerance says more about the drift than about the code.
    #
    # So the check is applied EARLY, at the same reference time as check A, where
    # the load is at full intensity and the drift has not taken over. The
    # end-of-run figure is printed alongside as information.
    #
    # Traces are normalised by the peak over all traces OF THE SAME KIND, not by
    # their own peak: uy is zero by symmetry here, and dividing it by its own
    # 1e-9 noise floor reports 180% for what is nothing at all.
    if args.compare:
        el2, ac2 = load(args.compare)
        for kind, suffix, pairs in (("displacement", "semd", ((el, el2), (ac, ac2))),
                                    ("pressure", "semp", ((ac, ac2),))):
            worst_early, worst_late = ("", 0.0), ("", 0.0)
            ntr = 0
            for h1, h2 in pairs:
                keys = [k for k in h1 if k.endswith(suffix)]
                if not keys:
                    continue
                peak = max(np.abs(h1[k][:]).max() for k in keys)
                if peak == 0:
                    continue
                for k in keys:
                    a, b = trace(h1, k), trace(h2, k)
                    ntr += 1
                    early = abs(a[it_ref] - b[it_ref]) / peak
                    late = np.abs(a - b).max() / peak
                    if early > worst_early[1]:
                        worst_early = (k, early)
                    if late > worst_late[1]:
                        worst_late = (k, late)
            if ntr == 0:
                continue
            c.report(f"{kind} agreement vs {args.compare}",
                     worst_early[1] < args.rtol_compare,
                     f"{worst_early[1]:.3e} of peak at t = {t_ref:.0f} s "
                     f"({worst_early[0]}), limit {args.rtol_compare:g}; "
                     f"drifts to {worst_late[1]:.3e} by t = {nstep * dt:.0f} s "
                     f"({worst_late[0]}), over {ntr} traces")

    return c.done()


if __name__ == "__main__":
    sys.exit(main())
