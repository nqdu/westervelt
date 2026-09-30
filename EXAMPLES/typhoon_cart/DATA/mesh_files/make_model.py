#!/usr/bin/env python3
"""Write the mesh interfaces and the tomography files for typhoon_cart.

Everything is derived from ``typhoon_setup.py`` so the mesh, the material model
and the boundary load cannot disagree about where the coast, the PML and the
taper zones are.

    python3 DATA/mesh_files/make_model.py            # write the model
    python3 DATA/mesh_files/make_model.py --check    # audit OUTPUT_FILES/database.h5
    python3 DATA/mesh_files/make_model.py --plot     # + a model slice png

Two notes on the tomography format, both taken from the reader itself
(``src/database/interp_model.cpp``) rather than from ``docs/mesh.md``:

* the grid must be **uniform** -- ``interp_acoustic_model`` rebuilds the axes as
  ``linspace(min, max, n)`` and ``trilinear_interp`` assumes a constant spacing,
  so the x/y/z columns in the file are read and discarded;
* the point order is **x fastest, then y, then z** (``idx = (iz*ny + iy)*nx + ix``).
  ``docs/mesh.md`` says z fastest; the code does not.

Because the interpolation is trilinear in Q, the Q taper is written linear in Q
and the axes are chosen so the taper breakpoints fall exactly on grid nodes: the
file then reproduces the ramp instead of approximating it.
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))
import typhoon_setup as ts  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
TOMO_DIR = os.path.join(ts.example_dir(), "DATA", "tomo_files")

# Tomography axes. 21 nodes over 400 km is a 20 km spacing, which puts the Q
# taper breakpoints (|x| = 160 and 180 km) exactly on nodes; 101 nodes over
# 100 km gives 1 km in z, which does the same for the bottom taper (-68, -84 km)
# and keeps PREM's crustal discontinuities within 1 km of their true depth --
# well inside the 8 km vertical element size.
NX_TOMO, NY_TOMO = 21, 21
DZ_TOMO = 1.0


def write_interface(path, z_value):
    """A flat interface in the mesher's two-header-line format."""
    x = np.linspace(ts.XMIN, ts.XMAX, 2)
    y = np.linspace(ts.YMIN, ts.YMAX, 2)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("%f %f %f %f\n" % (ts.XMIN, ts.XMAX, ts.YMIN, ts.YMAX))
        fh.write("%d %d\n" % (x.size, y.size))
        for _ in range(y.size):
            for _ in range(x.size):
                fh.write("%f\n" % z_value)
    print(f"  {os.path.relpath(path, ts.example_dir())}: flat z = {z_value} km")


def _axes(zmin, zmax):
    nz = int(round((zmax - zmin) / DZ_TOMO)) + 1
    x = np.linspace(ts.XMIN, ts.XMAX, NX_TOMO)
    y = np.linspace(ts.YMIN, ts.YMAX, NY_TOMO)
    z = np.linspace(zmin, zmax, nz)
    return x, y, z


def _mesh3d(x, y, z):
    """Grids of shape (nz, ny, nx) -- the reader's own index order."""
    return np.meshgrid(z, y, x, indexing="ij")


def write_solid_tomo(path, taper=True):
    """PREM rock over the whole box, tag_mat 1, tag_att 1: rho vp vs Qk Qm."""
    x, y, z = _axes(ts.ZMIN, ts.ZTOP)
    zg, yg, xg = _mesh3d(x, y, z)

    rho, vp, vs, qk, qm = ts.prem_solid(-zg)
    if taper:
        qk = ts.taper_q(qk, xg, yg, zg)
        qm = ts.taper_q(qm, xg, yg, zg)

    _dump(path, x, y, z, xg, yg, zg, tag_mat=1, tag_att=1,
          columns=(rho, vp, vs, qk, qm))
    print(f"  {os.path.relpath(path, ts.example_dir())}: "
          f"{x.size}x{y.size}x{z.size}, Qmu {qm.min():.4g} .. {qm.max():.4g}")


def write_ocean_tomo(path, taper=True):
    """PREM sea water, tag_mat 0, tag_att 1: rho vp Qk."""
    x, y, z = _axes(ts.Z_SEAFLOOR, ts.ZTOP)
    zg, yg, xg = _mesh3d(x, y, z)

    rho, vp, qk = ts.prem_ocean(-zg)
    if taper:
        qk = ts.taper_q(qk, xg, yg, zg)

    _dump(path, x, y, z, xg, yg, zg, tag_mat=0, tag_att=1,
          columns=(rho, vp, qk))
    print(f"  {os.path.relpath(path, ts.example_dir())}: "
          f"{x.size}x{y.size}x{z.size}, Qkappa {qk.min():.4g} .. {qk.max():.4g}")


def write_receivers(path):
    """DATA/receivers.in from typhoon_setup.STATIONS.

    Positions are given in cube coordinates; on a spherical case they are mapped
    through cube2sph + the target rotation, because the solver locates receivers
    on the mesh AFTER xcube2sph has bent it, i.e. in geocentric coordinates.
    """
    cfg = ts.read_config().get("cube2sph") or {}
    spherical = bool(cfg.get("enabled", False))

    rows = []
    for net, sta, x, y, z in ts.STATIONS:
        if spherical:
            radius = float(cfg["radius"])
            cx, cy, cz = ts.cube2sph(np.array([x]), np.array([y]),
                                     np.array([z]), radius)
            rot = ts._rot_matrix(90.0 - float(cfg["central_lat"]),
                                 float(cfg["central_lon"]),
                                 float(cfg["rot_angle"]))
            x, y, z = rot @ np.array([cx[0], cy[0], cz[0]])
        rows.append(f"{net} {sta} {x:.6f} {y:.6f} {z:.6f}")

    with open(path, "w", encoding="utf-8") as fh:
        fh.write(f"{len(rows)}\n")
        fh.write("# written by make_model.py from typhoon_setup.STATIONS\n")
        fh.write("#   net sta x y z"
                 + ("  (geocentric, after cube2sph)" if spherical
                    else "  (km)") + "\n")
        fh.write("\n".join(rows) + "\n")
    print(f"  {os.path.relpath(path, ts.example_dir())}: {len(rows)} stations"
          + (" (mapped onto the sphere)" if spherical else ""))


def _dump(path, x, y, z, xg, yg, zg, tag_mat, tag_att, columns):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    table = np.column_stack(
        [xg.ravel(), yg.ravel(), zg.ravel()] + [c.ravel() for c in columns])
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("%f %f %f %f %f %f\n"
                 % (x[0], x[-1], y[0], y[-1], z[0], z[-1]))
        fh.write("%d %d %d\n" % (x.size, y.size, z.size))
        fh.write("%d %d\n" % (tag_mat, tag_att))
        np.savetxt(fh, table, fmt="%.6f")


# ------------------------------------------------------------------ checks

def check_database(mesh_file, database_file):
    """Audit the built database: the Q taper is the thing worth proving.

    ``xgen_database`` warns when min(Q) over absorbing elements drops below 250
    (``src/database/create_databases.cpp``). This reports the same number
    directly, so a clean run can be asserted rather than eyeballed in a log.

    Layout: every mesh.h5 dataset is the ranks' arrays concatenated along axis 0,
    and within one rank the elements are grouped by material type -- which is
    what ``Mesh::elem_offset`` indexes. ``database.h5`` stores one array per
    physics, holding just that physics' elements in the same rank-then-element
    order, so the two are matched by selecting ``elem_mat_type == imat`` inside
    each rank's block.
    """
    import h5py

    ok = True
    with h5py.File(mesh_file, "r") as fm, h5py.File(database_file, "r") as fd:
        is_abs = fm["is_abs"][:].astype(bool)
        mat_type = fm["elem_mat_type"][:]
        nelmnts = fm["nelmnts"][:]
        elem_o = np.concatenate([[0], np.cumsum(nelmnts)])
        print(f"  absorbing elements: {is_abs.sum()} of {is_abs.size}")

        for group, imat, names in (("fluid", 0, ("Qkinv",)),
                                   ("solid", 1, ("Qkinv", "Qminv"))):
            if group not in fd:
                continue
            # the mesh elements of this physics, rank by rank
            sel = np.concatenate([
                np.flatnonzero(mat_type[elem_o[r]:elem_o[r + 1]] == imat) + elem_o[r]
                for r in range(nelmnts.size)])
            abs_of_phys = is_abs[sel]

            for name in names:
                qinv = fd[f"{group}/{name}"][:]
                if qinv.shape[0] != sel.size:
                    raise SystemExit(
                        f"{group}/{name}: {qinv.shape[0]} rows but {sel.size} "
                        f"elements of that physics in the mesh")
                q = np.where(qinv > 0, 1.0 / np.maximum(qinv, 1e-30), np.inf)
                if abs_of_phys.sum() == 0:
                    print(f"  {group}/{name}: no absorbing element, skipped")
                    continue
                qmin = float(q[abs_of_phys].min())
                qmin_all = float(q.min())
                good = qmin >= ts.Q_PML_WARN
                ok = ok and good
                print(f"  {group}/{name}: min(Q) in the PML = {qmin:.4g} "
                      f"(model min = {qmin_all:.4g}, floor = {ts.Q_PML_WARN:.0f})"
                      f" -> {'OK' if good else 'FAIL'}")
    return ok


def plot_model(path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = np.linspace(ts.XMIN, ts.XMAX, 401)
    z = np.linspace(ts.ZMIN, ts.ZTOP, 401)
    xg, zg = np.meshgrid(x, z)
    yg = np.zeros_like(xg)

    _, vp, vs, _, qm = ts.prem_solid(-zg)
    qm = ts.taper_q(qm, xg, yg, zg)
    water = (zg > ts.Z_SEAFLOOR) & (xg > ts.COAST_X)
    vp = np.where(water, 1.45, vp)
    vs = np.where(water, np.nan, vs)

    fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True,
                             constrained_layout=True)
    for ax, field, label in ((axes[0], vp, "vp (km/s)"),
                             (axes[1], np.log10(qm), "log10 Qmu")):
        im = ax.pcolormesh(x, z, field, shading="auto", cmap="viridis")
        fig.colorbar(im, ax=ax, label=label)
        edge = ts.pml_inner_edges()
        for v in (edge["xmin"], edge["xmax"]):
            ax.axvline(v, color="w", lw=1.0, ls="--")
        ax.axhline(edge["zmin"], color="w", lw=1.0, ls="--")
        ax.axvline(ts.COAST_X, color="r", lw=1.2)
        ax.set_ylabel("z (km)")
    axes[1].set_xlabel("x (km)  --  land | ocean, PML edges dashed")
    fig.savefig(path, dpi=130)
    print(f"  {os.path.relpath(path, ts.example_dir())}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true",
                    help="audit OUTPUT_FILES/database.h5 instead of writing")
    ap.add_argument("--plot", action="store_true", help="also write a model slice")
    ap.add_argument("--no-taper", action="store_true",
                    help="write PREM's own Q everywhere. Only for showing what "
                         "the taper is for: xgen_database then warns that "
                         "attenuation is not tapered out before the PML.")
    args = ap.parse_args()

    if args.check:
        root = ts.example_dir()
        print("checking the built database ...")
        ok = check_database(os.path.join(root, "OUTPUT_FILES", "mesh.h5"),
                            os.path.join(root, "OUTPUT_FILES", "database.h5"))
        print("Q taper: " + ("OK" if ok else "FAILED"))
        return 0 if ok else 1

    print("writing mesh interfaces ...")
    write_interface(os.path.join(HERE, "interface_ocean_bottom.dat"),
                    ts.Z_SEAFLOOR)
    write_interface(os.path.join(HERE, "interface_top.dat"), ts.ZTOP)

    print("writing tomography models ...")
    taper = not args.no_taper
    if not taper:
        print("  !! Q taper DISABLED -- xgen_database will warn about the PML")
    write_solid_tomo(os.path.join(TOMO_DIR, "crust_prem.xyz"), taper)
    write_ocean_tomo(os.path.join(TOMO_DIR, "ocean_prem.xyz"), taper)

    print("writing receivers ...")
    write_receivers(os.path.join(ts.example_dir(), "DATA", "receivers.in"))

    if args.plot:
        print("plotting ...")
        plot_model(os.path.join(ts.example_dir(), "model_slice.png"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
