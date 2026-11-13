#!/usr/bin/env python3
"""Write the typhoon load onto the prescribed free surface.

``physical_groups.prescribed_free_surface`` splits the free surface by material
(``src/generate_mesh/get_discon.cpp``), so the mesher hands us two driven
surfaces and this script fills both from one pressure field:

======================  ========  =====  =========================  ============
surface                 physics   ncomp  record                     what it is
======================  ========  =====  =========================  ============
``dirichlet_pressure``  ``ac``    1      ``[chi][chi.][chi..]``     sea surface
``neumann_traction``    ``el``    3      ``[traction]``             land surface
======================  ========  =====  =========================  ============

Conventions, all taken from the solver rather than assumed:

* the fluid is written in the pressure potential, with ``p = -chi..``
  (``AcousticSolver::assemble_global_field``), so the prescribed acceleration is
  ``chi.. = -p`` and ``chi.``/``chi`` are its time integrals. Starting both at
  zero is what makes the load switch on smoothly -- the Holland vortex has zero
  anomaly at t = 0 by construction.
* ``apply_neumann`` adds ``traction * jacoSFw`` straight onto the right-hand side
  of ``M u.. + K u = F`` (``src/kernels/bc_impl.cpp``), so the file carries the
  physical traction ``t = sigma.n = -p n`` with ``n`` the surface's own outward
  normal.
* **units**: the solver runs in km, g/cm^3, km/s, s with every ``scaling.*`` set
  to 1, so its natural unit of stress is ``km^2 (g/cm^3) / s^2 = 1 GPa``. The
  Holland model returns Pa; ``typhoon_setup.PA_TO_CODE`` is the 1e-9 that bridges
  them. Get this wrong and the run is silently off by nine orders of magnitude.

Files go to ``BC_FIELD/<surface>_<physics>.bin.rank.%05d`` (``IO::BCFIELD_DIR``),
``nstep * nstages`` records back to back, ``float32``. ``BCManager::initialize``
checks the byte count exactly, so this script asserts the same number before it
exits.

**Time scheme**, read from ``simulation.time_scheme`` (docs/mesh.md, "record
times"). Times below are relative to the run's ``t0``:

* ``Newmark``: one record per step, record ``it`` at ``it * dt``.
* ``RK``: one record per stage, record ``it * nstages + istage`` at the end of
  that stage, ``(it - 1) * dt + gamma[istage + 1] * dt`` with ``gamma[nstages] = 1``,
  taken from ``simulation.RK``. The fields at ``-dt`` are zero, and the Holland
  ramp is clamped at ``t = 0``, so the load is still at rest there. The files only
  hold for the ``dt`` and ``gamma`` they were written with: rerun this script after
  changing either.

They are **partition dependent** -- both which rank owns a face and the order
within a rank come from METIS -- so they must be regenerated whenever NPROC
changes. ``run.sh`` does that for you.

    python3 wind_field/make_bc_fields.py [--no-taper] [--plot]
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import typhoon_setup as ts          # noqa: E402
from holland_model import micro_seis_hpa  # noqa: E402

REAL = np.float32                  # include/numerical.hpp, unless WSEM_USE_DOUBLE
NGLLSF = 25
BCFIELD_DIR = "BC_FIELD"

#: time steps evaluated at once. The pressure is analytic, so this only bounds
#: the peak resident set; the chi integration carries across chunk boundaries.
TIME_CHUNK = 500


def pressure_pa(x_km, y_km, t_s, taper):
    """Holland pressure anomaly (Pa) at points ``(x_km, y_km)`` and times ``t_s``.

    ``x_km``/``y_km`` are (npoint,), ``t_s`` is (ntime,); the result is
    (ntime, npoint). ``micro_seis_hpa`` is called directly rather than through
    ``micro_seis_pa`` because the mesh is already in km.
    """
    x = np.asarray(x_km)[None, :]
    y = np.asarray(y_km)[None, :]
    t = np.asarray(t_s)[:, None]
    dp = micro_seis_hpa(x, y, t, **ts.STORM) * 100.0
    return dp * taper[None, :]


def _cumtrapz(f, dt):
    """Cumulative trapezoid along axis 0, starting at zero.

    ``out[k] = dt * (f[0]/2 + f[1] + ... + f[k-1] + f[k]/2)``, written as a
    cumulative sum so the whole chunk is one vectorised pass.
    """
    c = np.cumsum(f, axis=0)
    return dt * (c - 0.5 * f[0][None, ...] - 0.5 * f)


def integrate_chi(ddchi, dt, carry=None):
    """Trapezoid-integrate chi.. twice along axis 0, resuming from a carry.

    Second-order, matching the Newmark scheme the solver applies these with, and
    the same recurrence the original SPECFEM-side script used. ``carry`` is the
    ``(ddchi, dchi, chi)`` triple of the sample immediately before this chunk, or
    None for the first chunk -- where chi = chi. = 0, which is what makes the
    load switch on smoothly.

    Returns ``(chi, dchi, carry_for_the_next_chunk)``.
    """
    if carry is None:
        dchi = _cumtrapz(ddchi, dt)
        chi = _cumtrapz(dchi, dt)
    else:
        dd_prev, dchi_prev, chi_prev = carry
        # prepend the previous sample so the step spanning the chunk boundary is
        # integrated exactly like every other one, then drop it again
        ext = np.concatenate([dd_prev[None, ...], ddchi], axis=0)
        dchi = dchi_prev + _cumtrapz(ext, dt)[1:]
        ext = np.concatenate([dchi_prev[None, ...], dchi], axis=0)
        chi = chi_prev + _cumtrapz(ext, dt)[1:]

    return chi, dchi, (ddchi[-1], dchi[-1], chi[-1])


def integrate_chi_simpson(ddchi, ddchi_mid, h, carry):
    """Integrate chi.. twice over consecutive intervals of lengths ``h``, 4th order.

    The RK records sit at the uneven stage times, and the trapezoid would cap the
    4th-order scheme at 2nd order, so each interval [a, b] uses Simpson's rule with
    the extra midpoint sample ``ddchi_mid``:

        chi.(b) = chi.(a) + h/6 (dd(a) + 4 dd(m) + dd(b))
        chi(b)  = chi(a) + h chi.(a) + h^2/6 (dd(a) + 2 dd(m))

    the second being Simpson on chi(b) - chi(a) - h chi.(a) = int_a^b (b - s) dd(s) ds.
    ``ddchi``/``ddchi_mid`` are (nint, ...) at the right ends and midpoints, ``h`` is
    (nint,), and ``carry`` is the ``(ddchi, dchi, chi)`` triple at the left end of
    the first interval. Returns ``(chi, dchi, carry_for_the_next_chunk)``.
    """
    dd_a, dchi_a, chi_a = carry
    chi = np.empty_like(ddchi)
    dchi = np.empty_like(ddchi)
    for k in range(ddchi.shape[0]):
        hk = h[k]
        chi_a = chi_a + hk * dchi_a + hk * hk / 6.0 * (dd_a + 2.0 * ddchi_mid[k])
        dchi_a = dchi_a + hk / 6.0 * (dd_a + 4.0 * ddchi_mid[k] + ddchi[k])
        dd_a = ddchi[k]
        chi[k], dchi[k] = chi_a, dchi_a
    return chi, dchi, (dd_a, dchi_a, chi_a)


def read_time_scheme():
    """``(nstages, gamma)`` of simulation.time_scheme, gamma with gamma[nstages] = 1.

    ``(1, None)`` for Newmark. Under RK the solver aborts on a boundary file unless
    gamma[0] = 0 (``prepare_boundary_conditions``), so this checks it up front.
    """
    sim = ts.read_config()["simulation"]
    scheme = sim.get("time_scheme", "Newmark")
    if scheme == "Newmark":
        return 1, None
    if scheme != "RK":
        raise SystemExit(f"time_scheme {scheme!r}: boundary files support Newmark and RK only")

    rk = sim["RK"]
    nstages = int(rk["stages"])
    gamma = np.asarray(rk["gamma"], dtype=float)
    if gamma.size != nstages:
        raise SystemExit(f"simulation.RK.gamma has {gamma.size} entries, stages = {nstages}")
    if gamma[0] != 0.0:
        raise SystemExit("simulation.RK.gamma[0] must be 0 for boundary files")
    return nstages, np.append(gamma, 1.0)


def record_times(it0, it1, dt, nstages, gamma):
    """Times of the records of steps it0 .. it1-1, in file order, relative to t0."""
    if gamma is None:
        return np.arange(it0, it1) * dt
    it, ist = np.meshgrid(np.arange(it0, it1), np.arange(nstages), indexing="ij")
    return ((it - 1) * dt + gamma[ist + 1] * dt).ravel()


class SurfaceWriter:
    """One BC_FIELD file: allocates it, fills it chunk by chunk, checks its size."""

    def __init__(self, surface, physics, rank, nstep, nfaces, ncomp, nfield):
        # nstep counts records here: nstep * nstages under RK
        self.path = os.path.join(
            BCFIELD_DIR, f"{surface}_{physics}.bin.rank.%05d" % rank)
        self.shape = (nstep, nfield, nfaces, NGLLSF, ncomp)
        self.nbytes = int(np.prod(self.shape)) * np.dtype(REAL).itemsize
        os.makedirs(BCFIELD_DIR, exist_ok=True)
        self.mm = np.memmap(self.path, dtype=REAL, mode="w+", shape=self.shape)

    def write(self, it0, fields):
        """fields: one (ntime, nfaces, NGLLSF, ncomp) array per field slot."""
        n = fields[0].shape[0]
        for islot, field in enumerate(fields):
            self.mm[it0:it0 + n, islot] = field.astype(REAL)

    def close(self, nstep, nfaces, ncomp, nfield):
        self.mm.flush()
        del self.mm
        actual = os.path.getsize(self.path)
        # exactly what BCManager::initialize's check_file_ computes
        expected = nstep * nfaces * NGLLSF * ncomp * nfield * np.dtype(REAL).itemsize
        if actual != expected or actual != self.nbytes:
            raise SystemExit(
                f"{self.path}: wrote {actual} bytes, solver expects {expected}")
        return expected


def build_surface(part, surface, physics, ncomp, nfield, nstep, dt, use_taper,
                  cube_cfg=None, nstages=1, gamma=None):
    """Evaluate and write one (rank, surface, physics) triple. Returns bytes."""
    surf = part.surface(surface, physics)
    nfaces = surf.coords.shape[0]
    if nfaces == 0:
        return 0

    # (nfaces, NGLLSF, 3) -> flat point list; the face/point axes are restored
    # on write, so the solver's own ordering is preserved untouched.
    coords = surf.coords.reshape(-1, 3)
    norm = surf.norm.reshape(-1, 3)
    npoint = coords.shape[0]
    assert npoint == nfaces * NGLLSF, (npoint, nfaces)

    # On a mesh xcube2sph has bent onto a sphere, the stored coordinates are
    # geocentric and the normals are radial. Invert the map to recover the cube
    # coordinates mesh.yaml is written in, so the storm position, the load taper
    # and the model geometry mean the same thing in both examples. The normals
    # need no such treatment: `t = -p n` uses whatever normal the surface
    # carries, and xcube2sph recomputed them on the deformed mesh.
    if cube_cfg is not None:
        xs, ys, _ = ts.sph2cube(coords[:, 0], coords[:, 1], coords[:, 2],
                                cube_cfg)
    else:
        xs, ys = coords[:, 0], coords[:, 1]

    taper = ts.load_taper(xs, ys) if use_taper else np.ones(npoint)

    nrec = nstep * nstages
    writer = SurfaceWriter(surface, physics, part.rank,
                           nrec, nfaces, ncomp, nfield)

    # RK starts from the state at -dt, where everything is zero
    carry = None
    t_prev = -dt
    if gamma is not None:
        carry = (np.zeros(npoint), np.zeros(npoint), np.zeros(npoint))

    for it0 in range(0, nstep, TIME_CHUNK):
        it1 = min(it0 + TIME_CHUNK, nstep)
        t = record_times(it0, it1, dt, nstages, gamma)
        p_pa = pressure_pa(xs, ys, t, taper)
        p = p_pa * ts.PA_TO_CODE                     # Pa -> GPa (code stress)

        if physics == "ac":
            ddchi = -p
            if gamma is None:
                chi, dchi, carry = integrate_chi(ddchi, dt, carry)
            else:
                # each record closes the interval from the previous one
                h = np.diff(np.concatenate([[t_prev], t]))
                t_mid = t - 0.5 * h
                ddchi_mid = -pressure_pa(xs, ys, t_mid, taper) * ts.PA_TO_CODE
                chi, dchi, carry = integrate_chi_simpson(ddchi, ddchi_mid, h, carry)
                t_prev = t[-1]
            shape = (-1, nfaces, NGLLSF, ncomp)
            writer.write(it0 * nstages, [chi.reshape(shape),
                                         dchi.reshape(shape),
                                         ddchi.reshape(shape)])
        else:
            # t_i = sigma_ij n_j = -p n_i, with n the stored outward normal
            trac = -p[:, :, None] * norm[None, :, :]
            writer.write(it0 * nstages, [trac.reshape(-1, nfaces, NGLLSF, ncomp)])

    return writer.close(nrec, nfaces, ncomp, nfield)


def plot_load(path, nstep, dt, use_taper):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = np.linspace(ts.XMIN, ts.XMAX, 301)
    y = np.linspace(ts.YMIN, ts.YMAX, 301)
    xg, yg = np.meshgrid(x, y)
    taper = (ts.load_taper(xg.ravel(), yg.ravel()) if use_taper
             else np.ones(xg.size))

    t_end = (nstep - 1) * dt
    p = pressure_pa(xg.ravel(), yg.ravel(), np.array([t_end]), taper)
    p = p.reshape(xg.shape) / 100.0                 # Pa -> hPa

    t = np.arange(nstep) * dt
    centre = pressure_pa(np.array([ts.STORM["x0_km"]]),
                         np.array([ts.STORM["y0_km"]]), t,
                         np.ones(1)).ravel() / 100.0

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), constrained_layout=True)
    im = axes[0].pcolormesh(x, y, p, shading="auto", cmap="RdBu_r")
    fig.colorbar(im, ax=axes[0], label="dp (hPa)")
    edge = ts.pml_inner_edges()
    for v in (edge["xmin"], edge["xmax"]):
        axes[0].axvline(v, color="k", lw=0.8, ls="--")
    for v in (edge["ymin"], edge["ymax"]):
        axes[0].axhline(v, color="k", lw=0.8, ls="--")
    axes[0].axvline(ts.COAST_X, color="g", lw=1.5)
    axes[0].set_title(f"prescribed surface load at t = {t_end:.0f} s")
    axes[0].set_xlabel("x (km), coast in green, PML edges dashed")
    axes[0].set_ylabel("y (km)")
    axes[0].set_aspect("equal")

    axes[1].plot(t, centre)
    axes[1].set_xlabel("t (s)")
    axes[1].set_ylabel("dp at the storm centre (hPa)")
    axes[1].grid(alpha=0.3)

    fig.savefig(path, dpi=130)
    print(f"  {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--no-taper", action="store_true",
                    help="prescribe the raw Holland field, PML columns included")
    ap.add_argument("--plot", action="store_true",
                    help="also write load_field.png")
    ap.add_argument("--mesh", default="OUTPUT_FILES/mesh.h5")
    ap.add_argument("--key", action="store_true",
                    help="print what the files depend on in config.yaml and exit; "
                         "run.sh regenerates them when it changes")
    args = ap.parse_args()

    nstep, dt = ts.read_time_stepping()
    nstages, gamma = read_time_scheme()
    if args.key:
        print(nstep, dt, "Newmark" if gamma is None else "RK " + ",".join(map(repr, gamma)))
        return 0

    from wsem import Mesh

    use_taper = not args.no_taper
    print(f"typhoon load: nstep = {nstep}, dt = {dt} s, "
          f"T = {nstep * dt:.1f} s, taper = {use_taper}, "
          f"{'RK, ' + str(nstages) + ' records per step' if gamma is not None else 'Newmark'}")
    print(f"storm: {ts.STORM}")

    total = 0
    with Mesh(args.mesh) as mesh:
        # xcube2sph sets is_spherical on the mesh it writes. Detecting it here
        # rather than taking a flag means the spherical example cannot be run
        # with Cartesian boundary fields by mistake.
        is_sph = bool(np.ravel(mesh.handle.attrs.get("is_spherical", [0]))[0])
        cube_cfg = ts.read_config()["cube2sph"] if is_sph else None
        print(f"{args.mesh}: {mesh.nprocs} partition(s), "
              f"{'spherical (cube2sph inverted)' if is_sph else 'cartesian'}")
        for part in mesh.partitions():
            for surface, physics, ncomp, nfield in (
                    ("dirichlet_pressure", "ac", 1, 3),
                    ("neumann_traction", "el", 3, 1)):
                nbytes = build_surface(part, surface, physics, ncomp, nfield,
                                       nstep, dt, use_taper, cube_cfg,
                                       nstages, gamma)
                if nbytes:
                    print(f"  rank {part.rank}: {surface}_{physics} "
                          f"{nbytes / 1024**2:.1f} MB")
                total += nbytes
    print(f"BC_FIELD: {total / 1024**3:.3f} GB")

    if args.plot:
        plot_load(os.path.join(ROOT, "load_field.png"), nstep, dt, use_taper)
    return 0


if __name__ == "__main__":
    sys.exit(main())
