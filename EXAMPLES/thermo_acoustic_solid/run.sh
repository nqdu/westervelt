#!/bin/bash
# Thermo-acoustic-solid demo: mesh -> database -> xtasi.
#
#   ./run.sh [nprocs] [--gpu_mode]
#
# The mesh is partitioned for nprocs, so xtasi must run with the same count.
# benchmark.py re-runs xtasi at several values of the thermal expansion alpha
# and cross-checks the uncoupled limit against xasi; run this first to confirm
# the deck itself is sound.
set -euo pipefail

nprocs=${1:-1}
shift || true
bin=../../bin

mkdir -p OUTPUT_FILES

mpirun -np $nprocs $bin/xmesh3D
mpirun -np $nprocs $bin/xgen_database
mpirun -np $nprocs $bin/xtasi "$@"

echo
echo "done. now run:  python3 benchmark.py"
