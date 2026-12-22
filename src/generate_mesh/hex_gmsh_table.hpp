#ifndef _WSEM_GENERATE_MESH_HEX_GMSH_TABLE_HPP_
#define _WSEM_GENERATE_MESH_HEX_GMSH_TABLE_HPP_


namespace WaveSem3D {

/**
 * GMSH hexahedron node ordering -> this code's control-node ordering.
 *
 * HEX_GMSH_TABLE[p] is the internal slot of the p-th node on a connectivity
 * line of external_mesh.dat. Internal slots run i fastest, then j, then k:
 * slot = NCTRL*NCTRL*k + NCTRL*j + i.
 *
 * GMSH numbers the 8 corners first, then (27-node only) the 12 mid-edge nodes
 * by the corner pair they join,
 *
 *    8:(0,1)   9:(0,3)  10:(0,4)  11:(1,2)  12:(1,5)  13:(2,3)
 *   14:(2,6)  15:(3,7)  16:(4,5)  17:(4,7)  18:(5,6)  19:(6,7)
 *
 * then the 6 face centres,
 *
 *   20:(0,3,2,1) z-   21:(0,1,5,4) y-   22:(0,4,7,3) x-
 *   23:(1,2,6,5) x+   24:(2,3,7,6) y+   25:(4,5,6,7) z+
 *
 * and the volume centre, 26. Note this is NOT the VTK triquadratic ordering
 * (share/io/VTKWriter.cpp), which numbers the edges ring by ring.
 *
 * The Python mesh generators write this order from FILE_TO_INTERNAL in
 * tools/wsem/hex_gmsh_order.py; keep the two in sync.
 */
#ifndef WSEM_USE_QUADRATIC_ELEMENT
inline constexpr int HEX_GMSH_TABLE[] = {0,1,3,2,4,5,7,6};
#else
inline constexpr int HEX_GMSH_TABLE[] = {
    // corners 0-7
     0,  2,  8,  6, 18, 20, 26, 24,
    // mid-edge nodes 8-19
     1,  3,  9,  5, 11,  7, 17, 15, 19, 21, 23, 25,
    // face centres 20-25
     4, 10, 12, 14, 16, 22,
    // volume centre 26
    13
};
#endif

} // namespace WaveSem3D

#endif
