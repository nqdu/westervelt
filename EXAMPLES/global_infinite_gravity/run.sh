#!/bin/bash
# Infinite-element reference-gravity example.
#
#   ./run.sh [nprocs]
#
# Builds the central-cube PREM globe (r = 0..6371) with the innermost mesh as a
# cube and the outer vacuum capped by ONE infinite-element layer, solves the
# reference Poisson problem with xfwd_grav0, and compares g to the analytic
# radial integral -G M(<r)/r^2 of the same profile (check_gravity.py).
#
# The infinite layer uses Gauss-Radau-Legendre radial basis functions (libgrl)
# on the mapped infinite element r(zeta) = 2 R_IN/(1-zeta), with a Dirichlet
# far-field phi = 0 on the "fixed_gravity" outer surface.
#
# Environment overrides (defaults in parentheses):
#   NP            MPI ranks (2)
#   R_IN          top of the vacuum buffer, above the free surface, km (12742)
#   R_OUT_FACTOR  R_out = R_OUT_FACTOR * R_IN, the mid (zeta=0) node   (2)
#   VAC_ELEMS     finite vacuum elements in [6371, R_IN]  (4)
#   NE            lateral elements per chunk edge         (6)
#   ORDER         1: 8-node elements with straight edges; 2: 27-node elements
#                 with curved interfaces, needs binaries built with
#                 -DWSEM_USE_LINEAR_ELEMENT=OFF (1)
#   BIN           directory of the binaries                (bin)
set -e

NP=${1:-${NP:-2}}
R_IN=${R_IN:-12742}
R_OUT_FACTOR=${R_OUT_FACTOR:-2}
VAC_ELEMS=${VAC_ELEMS:-4}
NE=${NE:-6}
ORDER=${ORDER:-1}

BIN=$(realpath ${BIN:-bin})
GEN=../../tools/wsem/global_mesh_cube.py

R_out=$(python3 -c "print(${R_IN} * ${R_OUT_FACTOR})")
export R_IN
echo "infinite-element gravity: NP=${NP}  R_in=${R_IN} km  R_out=${R_out} km (zeta=0)  ne=${NE}  order=${ORDER}"

mkdir -p OUTPUT_FILES

# 6-chunk central-cube PREM ball, a finite vacuum buffer [6371, R_IN] above the
# free surface, and one infinite radial cell anchored at R_IN whose second
# skeleton plane sits at R_out = 2 R_IN; the outermost faces are the
# fixed_gravity Dirichlet far-field surface.
python3 ${GEN} --out MESH --radius 6371 --core-half-size 566.958 \
    --lateral-elements ${NE} --cube-material 1 \
    --layers 1221.5:1:2 3480:0:6 6371:1:10 \
    --inf-inner-radius ${R_IN} --inf-outer-factor ${R_OUT_FACTOR} \
    --vacuum-elements ${VAC_ELEMS} --order ${ORDER}

mpirun -np ${NP} ${BIN}/xmesh3D
mpirun -np ${NP} ${BIN}/xgen_database

# drop stale rank files from a previous NP before writing the reference field
rm -f OUTPUT_FILES/grav0.rank*.txt
mpirun -np ${NP} ${BIN}/xfwd_grav0

python3 "../../tools/wsem/check_gravity.py"

echo
echo "done. reference field written to OUTPUT_FILES/gravity_field_inf.h5"
