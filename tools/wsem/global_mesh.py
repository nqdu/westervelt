#!/usr/bin/env python3
"""6-chunk cubed-sphere hex mesh for westervelt-global.

Writes the four files `xmesh3D` reads in external mode, from MESH/ in its
working directory (the default --out):

    external_mesh.dat              nelmnts npts / nodes / GMSH hex8 connectivity
    external_material.dat          nmaterial / types / per-element material id
    external_boundary_groups.dat   list of surface files (the Robin truncation)
    external_robin_surface.dat     outer vacuum faces (ielem, iside=5)

Geometry
--------
Six gnomonic chunks cover a spherical shell from ``--inner-radius`` to
``--radius``; an optional vacuum layer extends it to ``--radius + --vacuum-height``
so the gravitational potential has a meshed exterior (Elasto_Gravity.pdf,
section 6.4 option 1). Each chunk is parameterised by ``(u, v)`` with
``tan(u/R), tan(v/R) in [-1, 1]`` and by radius ``r``:

    d(u, v) = n + tan(u/R) t1 + tan(v/R) t2,     x = r * d / |d|

with ``(t1, t2, n)`` a right-handed orthonormal frame whose normal ``n`` is one
of the six cube-face directions. Chunk seams share nodes: nodes are keyed by
rounded physical coordinates, so an edge node seen from two chunks gets one id.

Layers are given as ``r_lo:r_hi:material_type:nz`` (radii in physical units;
``material_type`` is the mesh.yaml MaterialType: 0 fluid, 1 solid, 3 gravity).
Elements use the code's skeleton order ``4k + 2j + i`` with ``i -> u``,
``j -> v``, ``k -> radial``, written in GMSH hex8 order; the outer radial face
is therefore local side 5.

Limitation: the shell must not contain the centre (``inner-radius > 0``). The
gnomonic map degenerates at r = 0; meshing the inner core needs a conforming
central-cube topology, which is deferred.

Example
-------
    python3 global_mesh.py --out MESH --radius 6371 --inner-radius 3471 \\
        --lateral-elements 6 --vacuum-height 6371 --vacuum-elements 6 \\
        --layers 3471:6371:1:8
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

from vacuum_grading import add_grading_argument, describe, vacuum_fractions

# material type ids, mirroring src/mesh/MaterialType.hpp
FLUID, SOLID, POROUS, GRAVITY = 0, 1, 2, 3


def face_frames():
    """Right-handed (t1, t2, n) frames for the six cube faces: t1 x t2 = n,

    so that the element local axes (i, j, k) = (u, v, radial) are right-handed
    and the Jacobian of every element is positive.
    """
    return [
        (np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])),   # +z
        (np.array([1.0, 0.0, 0.0]), np.array([0.0, -1.0, 0.0]), np.array([0.0, 0.0, -1.0])),  # -z
        (np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0])),    # +x
        (np.array([0.0, 0.0, 1.0]), np.array([0.0, 1.0, 0.0]), np.array([-1.0, 0.0, 0.0])),   # -x
        (np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])),    # +y
        (np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]), np.array([0.0, -1.0, 0.0])),   # -y
    ]


def chunk_point(u: float, v: float, r: float, R: float,
                t1: np.ndarray, t2: np.ndarray, n: np.ndarray) -> np.ndarray:
    d = n + math.tan(u / R) * t1 + math.tan(v / R) * t2
    return r * d / np.linalg.norm(d)


class NodeTable:
    """Physical-coordinate keyed node table shared by all chunks.

    Seam nodes are computed from different chunk frames and agree only to a
    small tolerance, so merging must not rely on rounding to a fixed grid: a
    value near a grid boundary can round to different cells for the two frames
    and split the seam (which makes the mesher's MPI-boundary match fail). This
    hashes into cells of side `cell` and searches the 27 neighbouring cells for
    an existing node within `tol`, which is robust to that.
    """

    def __init__(self, tol: float = 1.0e-2, cell: float = 1.0):
        self.tol = tol
        self.cell = cell
        self.coords: list[np.ndarray] = []
        self.grid: dict[tuple, list[int]] = {}

    def _key(self, x: np.ndarray) -> tuple:
        return (int(np.floor(x[0] / self.cell)),
                int(np.floor(x[1] / self.cell)),
                int(np.floor(x[2] / self.cell)))

    def get(self, x: np.ndarray) -> int:
        k0 = self._key(x)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    for i in self.grid.get((k0[0]+dx, k0[1]+dy, k0[2]+dz), ()):
                        if np.linalg.norm(self.coords[i] - x) <= self.tol:
                            return i
        i = len(self.coords)
        self.coords.append(x.copy())
        self.grid.setdefault(k0, []).append(i)
        return i


def parse_layer(text: str):
    parts = text.split(":")
    if len(parts) != 4:
        raise argparse.ArgumentTypeError(
            f"layer {text!r} must be r_lo:r_hi:material_type:nz"
        )
    r_lo, r_hi, mat, nz = float(parts[0]), float(parts[1]), int(parts[2]), int(parts[3])
    if not (0.0 <= r_lo < r_hi):
        raise argparse.ArgumentTypeError(f"layer {text!r} needs 0 <= r_lo < r_hi")
    if nz < 1:
        raise argparse.ArgumentTypeError(f"layer {text!r} needs nz >= 1")
    return (r_lo, r_hi, mat, nz)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="MESH", help="output directory; xmesh3D reads its external_*.dat from MESH/ (default: MESH)")
    ap.add_argument("--radius", type=float, required=True, help="outer radius R")
    ap.add_argument("--inner-radius", type=float, required=True,
                    help="inner radius of the shell (> 0)")
    ap.add_argument("--lateral-elements", type=int, default=6,
                    help="elements per chunk edge (default: 6)")
    ap.add_argument("--layers", type=parse_layer, nargs="+", required=True,
                    metavar="r_lo:r_hi:mat:nz",
                    help="radial layers, bottom to top, below the vacuum cap")
    ap.add_argument("--vacuum-height", type=float, default=0.0,
                    help="thickness of the vacuum gravity cap (0 = none)")
    ap.add_argument("--vacuum-elements", type=int, default=2,
                    help="radial elements in the vacuum cap")
    add_grading_argument(ap)
    ap.add_argument("--robin-surface", default="robin",
                    help="name of the outer truncation surface (default: robin)")
    ap.add_argument("--inf-inner-radius", type=float, default=0.0,
                    help="inner radius R_in of the infinite-element layer; must be "
                         "> radius. 0 disables infinite elements (plain Robin cap)")
    ap.add_argument("--inf-outer-factor", type=float, default=5.0,
                    help="R_out = factor * R_in, the radius of the last GRL node")
    ap.add_argument("--fixed-surface", default="fixed_gravity",
                    help="name of the outer Dirichlet far-field surface")
    args = ap.parse_args()

    inf_mode = args.inf_inner_radius > 0.0
    if inf_mode and args.inf_inner_radius <= args.radius:
        raise SystemExit("--inf-inner-radius must be greater than --radius")
    if inf_mode and args.inf_outer_factor <= 1.0:
        raise SystemExit("--inf-outer-factor must be > 1")

    layers = list(args.layers)
    h_top = (layers[-1][1] - layers[-1][0]) / layers[-1][3]   # top element of the body
    vac_index = -1          # index of the finite vacuum layer, and its radial nodes
    vac_frac = []
    R_in = 0.0
    R_out = 0.0
    if inf_mode:
        R_in = args.inf_inner_radius
        R_out = args.inf_outer_factor * R_in
        vac_index = len(layers)
        layers.append((args.radius, R_in, GRAVITY, args.vacuum_elements))
        layers.append((R_in, R_out, GRAVITY, 1))
    elif args.vacuum_height > 0.0:
        vac_index = len(layers)
        layers.append((args.radius, args.radius + args.vacuum_height,
                       GRAVITY, args.vacuum_elements))
    if vac_index >= 0:
        vac_frac = vacuum_fractions(layers[vac_index][1] - args.radius, args.vacuum_elements,
                                    h_top, args.vacuum_grading)

    ne = args.lateral_elements
    if ne < 1:
        raise SystemExit("--lateral-elements must be >= 1")
    R = args.radius
    a = math.pi * R / 4.0  # tan(a/R) = 1

    nodes = NodeTable()
    conn: list[list[int]] = []
    elem_mat: list[int] = []
    robin_faces: list[tuple[int, int]] = []
    mat_types: list[int] = []

    def mat_index(m: int) -> int:
        if m not in mat_types:
            mat_types.append(m)
        return mat_types.index(m)

    for t1, t2, n in face_frames():
        for layer_idx, (r_lo, r_hi, mat, nz) in enumerate(layers):
            is_top_layer = (layer_idx == len(layers) - 1 and mat == GRAVITY)
            for k in range(nz):
                # the truncation faces are the outermost radial faces only, i.e.
                # the top cell of the top layer
                is_vacuum_top = is_top_layer and (k == nz - 1)
                r0 = r_lo + (r_hi - r_lo) * k / nz
                r1 = r_lo + (r_hi - r_lo) * (k + 1) / nz
                if layer_idx == vac_index:
                    r0 = r_lo + (r_hi - r_lo) * vac_frac[k]
                    r1 = r_lo + (r_hi - r_lo) * vac_frac[k + 1]
                for j in range(ne):
                    v0 = -a + 2 * a * j / ne
                    v1 = -a + 2 * a * (j + 1) / ne
                    for i in range(ne):
                        u0 = -a + 2 * a * i / ne
                        u1 = -a + 2 * a * (i + 1) / ne

                        p000 = nodes.get(chunk_point(u0, v0, r0, R, t1, t2, n))
                        p100 = nodes.get(chunk_point(u1, v0, r0, R, t1, t2, n))
                        p110 = nodes.get(chunk_point(u1, v1, r0, R, t1, t2, n))
                        p010 = nodes.get(chunk_point(u0, v1, r0, R, t1, t2, n))
                        p001 = nodes.get(chunk_point(u0, v0, r1, R, t1, t2, n))
                        p101 = nodes.get(chunk_point(u1, v0, r1, R, t1, t2, n))
                        p111 = nodes.get(chunk_point(u1, v1, r1, R, t1, t2, n))
                        p011 = nodes.get(chunk_point(u0, v1, r1, R, t1, t2, n))

                        # GMSH hex8: bottom face CCW, then top face
                        conn.append([p000, p100, p110, p010,
                                     p001, p101, p111, p011])
                        elem_mat.append(mat_index(mat))
                        if is_vacuum_top:
                            robin_faces.append((len(conn) - 1, 5))  # +radial side

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    npts = len(nodes.coords)
    nelmnts = len(conn)
    with open(out / "external_mesh.dat", "w") as f:
        f.write(f"{nelmnts} {npts}\n")
        for x in nodes.coords:
            f.write(f"{x[0]:.16e} {x[1]:.16e} {x[2]:.16e}\n")
        for c in conn:
            f.write(" ".join(str(i) for i in c) + "\n")

    with open(out / "external_material.dat", "w") as f:
        f.write(f"{len(mat_types)}\n")
        for m in mat_types:
            f.write(f"{m}\n")
        for ie, m in enumerate(elem_mat):
            f.write(f"{m} {ie}\n")

    surface_kind = args.fixed_surface if inf_mode else args.robin_surface
    surface_file = f"external_{surface_kind}_surface.dat"
    with open(out / surface_file, "w") as f:
        f.write(f"{len(robin_faces)}\n")
        for ie, iside in robin_faces:
            f.write(f"{ie} {iside}\n")
    with open(out / "external_boundary_groups.dat", "w") as f:
        f.write("# boundary surfaces for the external mesh\n")
        f.write(surface_file + "\n")

    print(f"global_mesh: {nelmnts} elements, {npts} nodes, "
          f"materials {mat_types}, outer faces {len(robin_faces)}")
    if inf_mode:
        print(f"global_mesh: infinite element layer [{R_in}, {R_out}], "
              f"surface '{surface_kind}'")
    if vac_frac:
        print("global_mesh: " + describe(vac_frac, layers[vac_index][1] - args.radius))
    print(f"global_mesh: wrote external_*.dat to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
