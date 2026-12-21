#!/usr/bin/env python3
"""Export a SPECFEM3D_GLOBE mesh as an external hex mesh for xmesh3D.

The solid/fluid Earth is taken element for element from the databases written
by SPECFEM3D_GLOBE's xmeshfem3D (run with SAVE_MESH_FILES = .true.), so a run
here uses the same elements -- doubling layers, central cube and all -- as the
SPECFEM run it is compared against. The only elements added are the ones the
full-gravity weak form needs and SPECFEM (Cowling approximation) does not have:
a vacuum buffer above the free surface capped by one infinite-element layer, as
in global_mesh_cube.py.

Input, per slice and region (1 crust/mantle, 2 outer core, 3 inner core):

    proc<iproc>_reg<ireg>_solver_data.bin
        nspec, nglob, x(nglob), y(nglob), z(nglob)   [normalised by R_EARTH]
        ibool(NGLLX,NGLLY,NGLLZ,nspec), idoubling(nspec), ...

Each element keeps its 8 corners (--order 1) or the 27 control nodes SPECFEM
itself uses for the geometry (--order 2, needs a WSEM_USE_QUADRATIC_ELEMENT
build); both are GLL points of the element, so nothing is interpolated. Nodes
are merged across slices and regions by coordinate, and the fictitious elements
SPECFEM keeps in the central cube are dropped.

Files written are the ones xmesh3D reads in external mode; see global_mesh.py.

Example
-------
    python3 specfem_globe_mesh.py --databases <run>/DATABASES_MPI --out MESH \
        --inf-inner-radius 12742 --vacuum-elements 4
"""

from __future__ import annotations

import argparse
import glob
import os
from pathlib import Path

import numpy as np
from scipy.io import FortranFile
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from vacuum_grading import add_grading_argument, describe, vacuum_fractions

FLUID, SOLID, POROUS, GRAVITY = 0, 1, 2, 3

# setup/constants.h
IFLAG_IN_FICTITIOUS_CUBE = 11
NGLL = 5

# GMSH node -> internal index (9k+3j+i, or 4k+2j+i): the p-th number on a
# connectivity line is the node at internal index FILE_TO_INTERNAL[order][p].
# Keep in sync with HEX_GMSH_TABLE in src/generate_mesh/hex_gmsh_table.hpp.
FILE_TO_INTERNAL = {
    1: [0, 1, 3, 2, 4, 5, 7, 6],
    2: [0, 2, 8, 6, 18, 20, 26, 24,
        1, 3, 9, 5, 11, 7, 17, 15, 19, 21, 23, 25,
        4, 10, 12, 14, 16, 22,
        13],
}

# the six faces of a hex as (axis, side): -x +x -y +y -z +z
FACES = [(0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (2, 1)]


def read_region(prefix):
    """Corner/control-node source data of one slice region."""
    f = FortranFile(prefix + "solver_data.bin", "r")
    nspec = int(f.read_ints(np.int32)[0])
    nglob = int(f.read_ints(np.int32)[0])
    x = f.read_reals(np.float32)
    y = f.read_reals(np.float32)
    z = f.read_reals(np.float32)
    ibool = f.read_ints(np.int32).reshape((NGLL, NGLL, NGLL, nspec), order="F") - 1
    idoubling = f.read_ints(np.int32)
    f.close()
    assert x.size == nglob and idoubling.size == nspec
    xyz = np.stack([x, y, z], axis=1).astype(np.float64)
    return xyz, ibool, idoubling


def element_faces(nc):
    """Local node grids of the six faces, shape (6, nc, nc), internal indexing."""
    idx = np.arange(nc**3).reshape(nc, nc, nc)  # [k, j, i]
    out = []
    for axis, side in FACES:
        s = (nc - 1) * side
        if axis == 0:
            out.append(idx[:, :, s])     # [k, j]
        elif axis == 1:
            out.append(idx[:, s, :])     # [k, i]
        else:
            out.append(idx[s, :, :])     # [j, i]
    return np.array(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--databases", required=True,
                    help="SPECFEM3D_GLOBE LOCAL_PATH (DATABASES_MPI)")
    ap.add_argument("--out", default="MESH", help="output directory; xmesh3D reads its external_*.dat from MESH/ (default: MESH)")
    ap.add_argument("--radius", type=float, default=6371.0,
                    help="R_EARTH in km; SPECFEM coordinates are scaled by it")
    ap.add_argument("--order", type=int, choices=(1, 2), default=1,
                    help="1: 8-node elements, 2: 27-node elements")
    ap.add_argument("--inf-inner-radius", type=float, default=0.0,
                    help="radius R_in where the vacuum buffer ends and the "
                         "infinite element begins; 0 writes no exterior at all")
    ap.add_argument("--inf-outer-factor", type=float, default=2.0)
    ap.add_argument("--vacuum-elements", type=int, default=4)
    add_grading_argument(ap)
    ap.add_argument("--fixed-surface", default="fixed_gravity")
    ap.add_argument("--merge-tolerance", type=float, default=2.0e-2,
                    help="km; SPECFEM stores single-precision coordinates")
    args = ap.parse_args()

    R = args.radius
    nc = args.order + 1
    nctrl = nc**3
    pick = np.linspace(0, NGLL - 1, nc).astype(int)   # GLL indices of the control nodes

    nproc = len(glob.glob(os.path.join(args.databases, "proc*_reg1_solver_data.bin")))
    if nproc == 0:
        raise SystemExit(f"no proc*_reg1_solver_data.bin in {args.databases}")

    # ---- gather elements --------------------------------------------------
    region_mat = {1: SOLID, 2: FLUID, 3: SOLID}
    pts, conn, elem_mat = [], [], []
    count = {1: 0, 2: 0, 3: 0}
    npts = 0
    for iproc in range(nproc):
        for ireg in (1, 2, 3):
            prefix = os.path.join(args.databases, f"proc{iproc:06d}_reg{ireg}_")
            xyz, ibool, idoubling = read_region(prefix)
            keep = np.ones(idoubling.size, dtype=bool)
            if ireg == 3:
                keep = idoubling != IFLAG_IN_FICTITIOUS_CUBE
            # (nspec, k, j, i) -> internal index nc*nc*k + nc*j + i
            c = ibool[np.ix_(pick, pick, pick)]              # [i, j, k, ispec]
            c = c.transpose(3, 2, 1, 0).reshape(-1, nctrl)[keep]
            used, inv = np.unique(c, return_inverse=True)
            pts.append(xyz[used] * R)
            conn.append(inv.reshape(c.shape) + npts)
            npts += used.size
            elem_mat += [region_mat[ireg]] * c.shape[0]
            count[ireg] += c.shape[0]
    pts = np.concatenate(pts)
    conn = np.concatenate(conn)
    elem_mat = np.array(elem_mat)

    # ---- merge nodes shared between slices and regions ----------------------
    pairs = cKDTree(pts).query_pairs(args.merge_tolerance, output_type="ndarray")
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])),
                       shape=(len(pts), len(pts)))
    nnode, label = connected_components(graph, directed=False)
    coords = np.zeros((nnode, 3))
    coords[label] = pts                     # any representative of the cluster
    conn = label[conn]

    # ---- checks: orientation, duplicates, watertightness --------------------
    corner = np.array([nc*nc*k + nc*j + i for k in (0, nc-1) for j in (0, nc-1)
                       for i in (0, nc-1)])
    P = coords[conn[:, corner]]             # [elem, 4k+2j+i, 3]
    e1, e2, e3 = P[:, 1] - P[:, 0], P[:, 2] - P[:, 0], P[:, 4] - P[:, 0]
    if np.any(np.einsum("ij,ij->i", np.cross(e1, e2), e3) <= 0.0):
        raise SystemExit("left-handed element in the SPECFEM mesh")
    if len(np.unique(np.sort(conn[:, corner], axis=1), axis=0)) != len(conn):
        raise SystemExit("duplicate elements after merging")

    faces = element_faces(nc)                                   # (6, nc, nc)
    fcorner = faces[:, [0, 0, -1, -1], [0, -1, 0, -1]]          # (6, 4)
    key = np.sort(conn[:, fcorner], axis=2).reshape(-1, 4)      # (nel*6, 4)
    _, finv, fcount = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    if fcount.max() > 2:
        raise SystemExit("a face is shared by more than two elements")
    bnd = np.flatnonzero(fcount[finv] == 1)                     # boundary faces
    bnd_elem, bnd_face = bnd // 6, bnd % 6
    r_face = np.linalg.norm(coords[conn[bnd_elem][np.arange(len(bnd))[:, None],
                                                  fcorner[bnd_face]]], axis=2)
    if np.abs(r_face - R).max() > 1.0e-3 * R:
        raise SystemExit("the mesh has a boundary face off the free surface: "
                         "it is not watertight")

    nearth = len(conn)
    print(f"specfem_globe_mesh: {nproc} slices, crust/mantle {count[1]}, outer core "
          f"{count[2]}, inner core {count[3]} elements; {nearth} in total, "
          f"{nnode} nodes, {len(bnd)} free-surface faces")

    # ---- exterior: vacuum buffer + one infinite-element layer ---------------
    mat_types = [SOLID, FLUID]
    mat_of = {SOLID: 0, FLUID: 1}
    elem_mat_idx = np.array([mat_of[m] for m in elem_mat])
    outer = []
    if args.inf_inner_radius > 0.0:
        R_in = args.inf_inner_radius
        R_out = args.inf_outer_factor * R_in
        if R_in <= R or args.inf_outer_factor <= 1.0:
            raise SystemExit("need --inf-inner-radius > --radius and --inf-outer-factor > 1")
        nvac = args.vacuum_elements
        # thickness of the top elements: the faces opposite to the free-surface ones
        r_elem = np.linalg.norm(coords[conn[bnd_elem][:, corner]], axis=2)
        h_top = float(np.median(R - r_elem.min(axis=1)))
        frac = vacuum_fractions(R_in - R, nvac, h_top, args.vacuum_grading)
        shells = [R + (R_in - R) * f for f in frac] + [R_out]
        # radii of every control-node plane above the surface, bottom plane excluded
        planes = []
        for a, b in zip(shells[:-1], shells[1:]):
            planes += [a + (b - a) * m / (nc - 1) for m in range(1, nc)]

        # surface nodes, each carrying a radial column of new nodes
        fgrid = conn[bnd_elem][np.arange(len(bnd))[:, None, None], faces[bnd_face]]
        snodes = np.unique(fgrid)
        unit = coords[snodes] / np.linalg.norm(coords[snodes], axis=1)[:, None]
        col = np.full(nnode, -1)
        col[snodes] = np.arange(len(snodes))
        new = np.concatenate([r * unit for r in planes])
        coords = np.concatenate([coords, new])

        def node(plane, base):   # plane 0 is the free surface itself
            return base if plane == 0 else nnode + (plane - 1) * len(snodes) + col[base]

        # orient each surface grid so that (e_i x e_j) points outward
        p = coords[fgrid]
        nrm = np.cross(p[:, 0, -1] - p[:, 0, 0], p[:, -1, 0] - p[:, 0, 0])
        flip = np.einsum("ij,ij->i", nrm, p[:, 0, 0]) < 0.0
        fgrid[flip] = fgrid[flip].transpose(0, 2, 1)

        ext = []
        nshell = len(shells) - 1
        for s in range(nshell):
            lay = np.stack([node(s * (nc - 1) + m, fgrid) for m in range(nc)], axis=1)
            ext.append(lay.reshape(len(bnd), nctrl))        # [k, j, i]
        conn = np.concatenate([conn] + ext)
        mat_types.append(GRAVITY)
        elem_mat_idx = np.concatenate(
            [elem_mat_idx, np.full(nshell * len(bnd), len(mat_types) - 1)])
        first_outer = nearth + (nshell - 1) * len(bnd)
        outer = [(first_outer + i, 5) for i in range(len(bnd))]   # +radial side
        print(f"specfem_globe_mesh: vacuum buffer [{R}, {R_in}] in {nvac} layers ("
              f"{describe(frac, R_in - R)}), "
              f"infinite element skeleton [{R_in}, {R_out}], "
              f"{nshell * len(bnd)} exterior elements, surface '{args.fixed_surface}'")

    # ---- write --------------------------------------------------------------
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    order = FILE_TO_INTERNAL[args.order]
    with open(out / "external_mesh.dat", "w") as f:
        f.write(f"{len(conn)} {len(coords)}\n")
        np.savetxt(f, coords, fmt="%.9g")
        np.savetxt(f, conn[:, order], fmt="%d")
    with open(out / "external_material.dat", "w") as f:
        f.write(f"{len(mat_types)}\n")
        for m in mat_types:
            f.write(f"{m}\n")
        np.savetxt(f, np.stack([elem_mat_idx, np.arange(len(conn))], axis=1), fmt="%d")
    with open(out / "external_boundary_groups.dat", "w") as f:
        f.write("# boundary surfaces for the external mesh\n")
        if outer:
            surface_file = f"external_{args.fixed_surface}_surface.dat"
            f.write(surface_file + "\n")
            with open(out / surface_file, "w") as g:
                g.write(f"{len(outer)}\n")
                for ie, iside in outer:
                    g.write(f"{ie} {iside}\n")

    print(f"specfem_globe_mesh: {len(conn)} elements, {len(coords)} nodes, "
          f"materials {mat_types}, order {args.order}, wrote external_*.dat to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
