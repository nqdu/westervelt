#!/bin/bash
# Central-cube PREM reference-gravity benchmark.
#
# 6 cubed-sphere chunks on the 6 faces of a central cube (SPECFEM3D_GLOBE-style
# topology, no mesh doubling), full PREM r=0..6371, plus a vacuum gravity cap.
# xfwd_grav0 solves the reference Poisson problem and check_gravity.py compares
# g to the analytic radial integral of the same PREM profile.
set -e

NP=${NP:-2}
BIN=../../bin
GEN=../../tools/wsem/global_mesh_cube.py

# R = 6371. Central cube as in SPECFEM3D_GLOBE (Earth): R_CENTRAL_CUBE = 982 km
# so c = 982/sqrt(3) = 566.958 (corners at 982 < ICB 1221.5), with the same 0.41
# face inflation.
# layers: inner core shell -> outer core (fluid) -> mantle (solid) -> vacuum.
# The vacuum cap is a finite buffer up to R_in = 2 R_earth (above the free
# surface) capped by a single mapped infinite element anchored at R_in, whose
# second skeleton plane sits at R_out = 2 R_in and which reaches r = infinity.
python3 ${GEN} --out MESH --radius 6371 --core-half-size 566.958 \
    --lateral-elements 6 --cube-material 1 \
    --layers 1221.5:1:2 3480:0:6 6371:1:10 \
    --inf-inner-radius 12742 --inf-outer-factor 2 --vacuum-elements 4

mpirun -np ${NP} ${BIN}/xmesh3D
mpirun -np ${NP} ${BIN}/xgen_database
rm -f OUTPUT_FILES/grav0.rank*.txt   # drop stale ranks from a different NP
mpirun -np ${NP} ${BIN}/xfwd_grav0
python3 "../../tools/wsem/check_gravity.py"

echo "regression_prem_cube: OK"
