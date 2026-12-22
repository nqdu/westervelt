"""GMSH hexahedron node order of external_mesh.dat, shared by the mesh generators.

The p-th number on a connectivity line is the node at internal index
FILE_TO_INTERNAL[order][p], where the internal index runs i fastest, then j,
then k: 4k+2j+i for 8-node elements (order 1), 9k+3j+i for 27-node elements
(order 2). Keep in sync with HEX_GMSH_TABLE in
src/generate_mesh/hex_gmsh_table.hpp.
"""

FILE_TO_INTERNAL = {
    1: [0, 1, 3, 2, 4, 5, 7, 6],
    2: [0, 2, 8, 6, 18, 20, 26, 24,
        1, 3, 9, 5, 11, 7, 17, 15, 19, 21, 23, 25,
        4, 10, 12, 14, 16, 22,
        13],
}
