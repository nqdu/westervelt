#!/usr/bin/env python3
"""Write the prescribed top pressure of the plane-wave column, for xwestervelt.

The mesher turns the top free surface into the driven surface "dirichlet_pressure"
(mesh.yaml, physical_groups.prescribed_free_surface). For xwestervelt the unknown is
the pressure itself, so its Dirichlet records are

    [u][v][a] = [p][dp/dt][d2p/dt2],     each (nfaces_local, NGLLSF, 1),

IN THE SOLVER'S UNITS: p / scale_pressure, dp/dt * T / scale_pressure and
d2p/dt2 * T^2 / scale_pressure, with scale_pressure = scaling.force * L and the time
unit T = L sqrt(scaling.density / scaling.modulus) (BCManager does not rescale). One
record per Newmark step, record it at t0 + it * dt; t0 = 0 here (no point source).
Files: BC_FIELD/dirichlet_pressure_ac.bin.rank.%05d, one per rank owning faces,
partition dependent (docs/mesh.md, "Boundary field files").

    python3 make_bc.py <run_dir> [--double]
"""

import argparse
import os
import sys

import h5py
import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import params as P  # noqa: E402

NGLLSF, NPHYS, AC = 25, 4, 0
SURFACE = "dirichlet_pressure"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--double", action="store_true", help="WSEM_USE_DOUBLE build")
    ap.add_argument("--stf", choices=sorted(P.DRIVES), default="sine",
                    help="time function of the top pressure (params.py); the benchmark uses sine")
    a = ap.parse_args()
    real = np.float64 if a.double else np.float32

    with open(os.path.join(a.run_dir, "DATA", "config.yaml")) as f:
        cfg = yaml.safe_load(f)
    sim = cfg["simulation"]
    if sim.get("time_scheme", "Newmark") != "Newmark":
        sys.exit("make_bc.py writes one record per Newmark step only")
    dt, nstep = float(sim["dt"]), int(sim["nstep"])
    sc = cfg.get("scaling", {})
    with h5py.File(os.path.join(a.run_dir, "OUTPUT_FILES", "mesh.h5"), "r") as f:
        L = float(np.ravel(f.attrs["SCALE_LENGTH"])[0])
        nproc = int(np.ravel(f.attrs["nprocs"])[0])
        g = f["boundary_surfaces/" + SURFACE]
        nf = g["nfaces"][:]
        fptr = g["face_ptr"][:]
    p_unit = float(sc.get("force", 1.0)) * L
    t_unit = L * np.sqrt(float(sc.get("density", 1.0)) / float(sc.get("modulus", 1.0)))

    t = np.arange(nstep) * dt
    p, p1, p2 = P.DRIVES[a.stf](t)
    u, v, acc = p / p_unit, p1 * t_unit / p_unit, p2 * t_unit ** 2 / p_unit

    os.makedirs(os.path.join(a.run_dir, "BC_FIELD"), exist_ok=True)
    nwritten = 0
    for rank in range(nproc):
        fp = fptr[rank * (NPHYS + 1):(rank + 1) * (NPHYS + 1)]
        nloc = int(fp[AC + 1] - fp[AC])
        if nloc == 0:
            continue
        # the field is uniform over the surface: every face point gets the same value
        rec = np.empty((nstep, 3, nloc * NGLLSF), dtype=real)
        rec[:, 0, :] = u[:, None]
        rec[:, 1, :] = v[:, None]
        rec[:, 2, :] = acc[:, None]
        name = os.path.join(a.run_dir, "BC_FIELD", f"{SURFACE}_ac.bin.rank.{rank:05d}")
        rec.tofile(name)
        assert os.path.getsize(name) == nstep * 3 * nloc * NGLLSF * np.dtype(real).itemsize
        nwritten += nloc
    if nwritten != int(nf.sum()):
        sys.exit(f"wrote {nwritten} faces, the surface has {int(nf.sum())}")
    print(f"{a.run_dir}: {nwritten} faces over {nproc} rank(s), {nstep} records, {a.stf}, "
          f"P0 = {P.P0:.6g} Pa, units p {p_unit:g} Pa, t {t_unit:g} s")


if __name__ == "__main__":
    main()
