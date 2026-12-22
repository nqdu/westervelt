#!/usr/bin/env python3
"""6-chunk cubed sphere with a central cube (SPECFEM3D_GLOBE-style topology).

The ball is filled by 6 cubed-sphere chunks attached to the 6 faces of a central
cube of half-size c, plus the cube itself. This removes the r = 0 singularity of
the pure cubed sphere: the innermost elements are regular hexes of the cube.

Conformity
----------
Each chunk face is parameterised by (u, v) in [-1, 1]^2 and radius r. A point on
the cube is addressed by its unit-cube coordinates fact in [-1, 1]^3 and mapped
through the same deformation SPECFEM3D_GLOBE uses for its central cube
(compute_coord_central_cube):

    C(fact)  = map_cube(fact)               cube point (faces bulged outward)
    dir      = C / |C|
    P(u,v,r) = r * dir                      fact = n + u t1 + v t2 on a face

so at r = |C| the chunk node lands exactly on the cube point C(u, v). The central
cube is a uniform ne^3 hex grid under the same map, whose face nodes are the same
points, so chunk and cube nodes coincide and are merged by coordinate. The
inflation factor (0.41, as in setup/constants.h.in) leaves the corners at
c*sqrt(3) and pushes each face centre out to c*(1 + 2*0.41/pi).

Spherical interfaces at radii R_1 < R_2 < ... are honoured: within each radial
interval the radius is interpolated from its inner value to R_k, and the inner
value of every layer above the first is spherical, so all interfaces above the
cube are exact spheres.

Element order
-------------
--order 1 writes 8-node elements, whose faces are flat between corners on the
spheres; on 6 elements per chunk edge they enclose 3.1 % less volume than the
spheres. --order 2 writes 27-node elements: every control node, mid-edge, face
centre and volume centre included, is placed by the same map, so an interface
is a curved surface through nodes on its sphere and the volume deficit falls to
about 6.5e-05. It needs a build with -DWSEM_USE_LINEAR_ELEMENT=OFF.

Files written are the ones xmesh3D reads in external mode, from MESH/ in its
working directory; see global_mesh.py.

Example
-------
    # R_CENTRAL_CUBE = 982 km (SPECFEM3D_GLOBE Earth default) -> c = 982/sqrt(3)
    python3 global_mesh_cube.py --out MESH --radius 6371 --core-half-size 566.958 \
        --lateral-elements 6 --cube-material 1 \
        --layers 1221.5:1:2 3480:0:6 6371:1:10 \
        --inf-inner-radius 12742 --inf-outer-factor 2 --vacuum-elements 4
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

from hex_gmsh_order import FILE_TO_INTERNAL
from vacuum_grading import add_grading_argument, describe, vacuum_fractions

FLUID, SOLID, POROUS, GRAVITY = 0, 1, 2, 3

# SPECFEM3D_GLOBE central-cube face-inflation factor (setup/constants.h.in); a
# flat cube would use 0.
CENTRAL_CUBE_INFLATE_FACTOR = 0.41


def face_frames():
    """Right-handed (t1, t2, n) frames for the six cube faces: t1 x t2 = n."""
    return [
        (np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])),   # +z
        (np.array([1.0, 0.0, 0.0]), np.array([0.0, -1.0, 0.0]), np.array([0.0, 0.0, -1.0])),  # -z
        (np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0])),    # +x
        (np.array([0.0, 0.0, 1.0]), np.array([0.0, 1.0, 0.0]), np.array([-1.0, 0.0, 0.0])),   # -x
        (np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])),    # +y
        (np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]), np.array([0.0, -1.0, 0.0])),   # -y
    ]


class NodeTable:
    """Coordinate-keyed node table with neighbour search (robust to round-off)."""

    def __init__(self, tol: float = 1.0e-2, cell: float = 5.0):
        self.tol = tol
        self.cell = cell
        self.coords: list[np.ndarray] = []
        self.grid: dict[tuple, list[int]] = {}

    def _key(self, x):
        return (int(np.floor(x[0]/self.cell)), int(np.floor(x[1]/self.cell)),
                int(np.floor(x[2]/self.cell)))

    def get(self, x):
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


def parse_layer(text):
    p = text.split(":")
    if len(p) != 3:
        raise argparse.ArgumentTypeError(f"layer {text!r} must be r_outer:mat:nz")
    return (float(p[0]), int(p[1]), int(p[2]))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="MESH", help="output directory; xmesh3D reads its external_*.dat from MESH/ (default: MESH)")
    ap.add_argument("--radius", type=float, required=True)
    ap.add_argument("--core-half-size", type=float, required=True,
                    help="SPECFEM3D_GLOBE central-cube radius_cube = "
                         "R_CENTRAL_CUBE/sqrt(3) (corners reach c*sqrt(3), so "
                         "c*sqrt(3) < first interface)")
    ap.add_argument("--lateral-elements", type=int, default=6)
    ap.add_argument("--cube-material", type=int, default=SOLID)
    ap.add_argument("--layers", type=parse_layer, nargs="+", required=True,
                    metavar="r_outer:mat:nz",
                    help="spherical interfaces above the cube, low to high; the "
                         "first layer spans [cube face, first r_outer]")
    ap.add_argument("--vacuum-height", type=float, default=0.0)
    ap.add_argument("--vacuum-elements", type=int, default=2)
    add_grading_argument(ap)
    ap.add_argument("--robin-surface", default="robin")
    ap.add_argument("--inf-inner-radius", type=float, default=0.0,
                    help="radius R_in at which the finite vacuum buffer ends and the "
                         "infinite element begins; must be strictly above the free "
                         "surface (--radius). 0 disables infinite elements (plain "
                         "Robin cap)")
    ap.add_argument("--inf-outer-factor", type=float, default=2.0,
                    help="R_out = factor * R_in, the radius of the infinite "
                         "element's mid node (zeta = 0). The default 2 puts the "
                         "decay pole of the radial map r(zeta) = 2 R_in/(1-zeta) "
                         "at the origin, so zeta = 1 is r = infinity")
    ap.add_argument("--fixed-surface", default="fixed_gravity",
                    help="name of the outer Dirichlet far-field surface")
    ap.add_argument("--order", type=int, choices=(1, 2), default=1,
                    help="1: 8-node elements with straight edges; 2: 27-node "
                         "elements whose extra nodes sit on the same map, so the "
                         "interfaces are curved (needs a build with "
                         "-DWSEM_USE_LINEAR_ELEMENT=OFF)")
    args = ap.parse_args()

    R = args.radius
    c = args.core_half_size
    ne = args.lateral_elements
    if c * math.sqrt(3.0) >= min(l[0] for l in args.layers):
        raise SystemExit("core-half-size too large: c*sqrt(3) must stay below the "
                         "first spherical interface")

    inf_mode = args.inf_inner_radius > 0.0
    if inf_mode and args.inf_inner_radius <= R:
        raise SystemExit("--inf-inner-radius must be greater than --radius: the "
                         "buffer zone has to sit entirely above the free surface")
    if inf_mode and args.inf_outer_factor <= 1.0:
        raise SystemExit("--inf-outer-factor must be > 1")

    layers = list(args.layers)
    # thickness of the top element of the body (above the cube's corners if the
    # body has a single layer)
    r_below = layers[-2][0] if len(layers) > 1 else c * math.sqrt(3.0)
    h_top = (layers[-1][0] - r_below) / layers[-1][2]
    vac_index = -1          # index of the finite vacuum layer, and its radial nodes
    vac_frac = []
    R_in = 0.0
    R_out = 0.0
    if inf_mode:
        # finite vacuum buffer [R, R_in] followed by ONE infinite cell whose two
        # radial skeleton planes sit at R_in (zeta = -1) and R_out (zeta = 0);
        # the cell itself reaches r = infinity at zeta = 1.
        R_in = args.inf_inner_radius
        R_out = args.inf_outer_factor * R_in
        vac_index = len(layers)
        vac_frac = vacuum_fractions(R_in - layers[-1][0], args.vacuum_elements, h_top,
                                    args.vacuum_grading)
        layers.append((R_in, GRAVITY, args.vacuum_elements))
        layers.append((R_out, GRAVITY, 1))
    elif args.vacuum_height > 0.0:
        vac_index = len(layers)
        vac_frac = vacuum_fractions(args.vacuum_height, args.vacuum_elements, h_top,
                                    args.vacuum_grading)
        layers.append((layers[-1][0] + args.vacuum_height, GRAVITY, args.vacuum_elements))

    # nc control nodes per element edge; nsub lattice steps per chunk edge.
    # local[p] is the (i, j, k) lattice offset of the p-th node of an element
    # line, i along u (cube x), j along v (cube y), k radial (cube z).
    nc = args.order + 1
    nsub = ne * (nc - 1)
    local = [(q % nc, (q // nc) % nc, q // (nc * nc)) for q in FILE_TO_INTERNAL[args.order]]

    nodes = NodeTable()
    conn, elem_mat, outer_faces = [], [], []
    mat_types = []

    def mat_index(m):
        if m not in mat_types:
            mat_types.append(m)
        return mat_types.index(m)

    # ---- central cube: uniform ne^3 hex grid under the SPECFEM3D_GLOBE map --
    # compute_coord_central_cube: unit-cube coordinates fact in [-1,1]^3 are
    # scaled by c and each face bulged by CENTRAL_CUBE_INFLATE_FACTOR. Corners
    # (|fact| = sqrt(3)) are unchanged at radius c*sqrt(3).
    def map_cube(fact):
        fx, fy, fz = fact
        xi, eta, gam = 0.5*math.pi*fx, 0.5*math.pi*fy, 0.5*math.pi*fz
        F = CENTRAL_CUBE_INFLATE_FACTOR / math.pi
        return np.array([
            c * fx * (1.0 + (math.cos(eta) + math.cos(gam)) * F),
            c * fy * (1.0 + (math.cos(xi) + math.cos(gam)) * F),
            c * fz * (1.0 + (math.cos(xi) + math.cos(eta)) * F),
        ])

    # control nodes on the lattice of step 1/(nc-1) element, in GMSH order
    def cube_node(ix, iy, iz):
        return nodes.get(map_cube((-1.0 + 2.0*ix/nsub,
                                   -1.0 + 2.0*iy/nsub,
                                   -1.0 + 2.0*iz/nsub)))

    for iz in range(ne):
        for iy in range(ne):
            for ix in range(ne):
                p = [cube_node(ix*(nc-1) + a, iy*(nc-1) + b, iz*(nc-1) + d)
                     for a, b, d in local]
                conn.append(p)
                elem_mat.append(mat_index(args.cube_material))

    # per-radial-cell material, independent of (u,v)
    layer_mat = []
    for (r_hi, mat, nz) in layers:
        layer_mat += [mat] * nz
    nlev = len(layer_mat) + 1

    # ---- chunks ------------------------------------------------------------
    for t1, t2, n in face_frames():
        cols = [[None]*(nsub+1) for _ in range(nsub+1)]
        for i in range(nsub+1):
            for j in range(nsub+1):
                u = -1.0 + 2.0*i/nsub
                v = -1.0 + 2.0*j/nsub
                C = map_cube(n + u*t1 + v*t2)
                r_cube = float(np.linalg.norm(C))
                direc = C / r_cube

                # every control-node level of the column, nc-1 per element;
                # the levels inside an element are equally spaced in radius
                radii = [r_cube]
                for il, (r_hi, mat, nz) in enumerate(layers):
                    r_in = radii[-1]
                    if il == vac_index:
                        frac = vac_frac
                    else:
                        frac = [m / nz for m in range(nz + 1)]
                    for m in range(1, nz + 1):
                        for s in range(1, nc):
                            f = frac[m-1] + (frac[m] - frac[m-1]) * s / (nc - 1)
                            radii.append(r_in + (r_hi - r_in) * f)

                cols[i][j] = [nodes.get(r * direc) for r in radii]

        for i in range(ne):
            for j in range(ne):
                for k in range(nlev - 1):
                    conn.append([cols[i*(nc-1) + a][j*(nc-1) + b][k*(nc-1) + d]
                                 for a, b, d in local])
                    elem_mat.append(mat_index(layer_mat[k]))
                    if k == nlev - 2 and layers[-1][1] == GRAVITY:
                        outer_faces.append((len(conn) - 1, 5))  # +radial side

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    npts = len(nodes.coords)
    nelmnts = len(conn)

    with open(out / "external_mesh.dat", "w") as f:
        f.write(f"{nelmnts} {npts}\n")
        for x in nodes.coords:
            # ten digits: with fewer, an interface node is off its sphere by more than
            # the 1e-6 the 1-D model reader allows to pick the side of a density jump
            f.write("%.10g %.10g %.10g\n" % (x[0], x[1], x[2]))
        for cc in conn:
            f.write(" ".join(str(i) for i in cc) + "\n")

    with open(out / "external_material.dat", "w") as f:
        f.write(f"{len(mat_types)}\n")
        for m in mat_types:
            f.write(f"{m}\n")
        for ie, m in enumerate(elem_mat):
            f.write(f"{m} {ie}\n")

    surface_kind = args.fixed_surface if inf_mode else args.robin_surface
    surface_file = f"external_{surface_kind}_surface.dat"
    with open(out / surface_file, "w") as f:
        f.write(f"{len(outer_faces)}\n")
        for ie, iside in outer_faces:
            f.write(f"{ie} {iside}\n")
    with open(out / "external_boundary_groups.dat", "w") as f:
        f.write("# boundary surfaces for the external mesh\n")
        f.write(surface_file + "\n")

    print(f"global_mesh_cube: {nelmnts} elements ({nc**3} nodes each), {npts} nodes, "
          f"materials {mat_types}, outer faces {len(outer_faces)}")
    if inf_mode:
        print(f"global_mesh_cube: vacuum buffer [{R}, {R_in}] above the free "
              f"surface, infinite element skeleton [{R_in}, {R_out}] "
              f"(= {args.inf_outer_factor} R_in) reaching r = inf, "
              f"surface '{surface_kind}'")
    if vac_frac:
        print("global_mesh_cube: " + describe(
            vac_frac, layers[vac_index][0] - layers[vac_index - 1][0]))
    print(f"global_mesh_cube: cube material {args.cube_material}, c={c}, "
          f"wrote external_*.dat to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
