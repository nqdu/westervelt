#!/bin/bash
# Viscoacoustic benchmark: mesh -> database -> acoustic solver -> comparison.
#
#   ./run.sh [nprocs] [--gpu_mode]
set -euo pipefail

nprocs=${1:-1}
if [ "$#" -gt 0 ]; then
    shift
fi
bindir=../../bin

mkdir -p OUTPUT_FILES

mpirun -np "$nprocs" "$bindir/xmesh3D"
mpirun -np "$nprocs" "$bindir/xgen_database"
mpirun -np "$nprocs" "$bindir/xfwd_ac" "$@"
python3 benchmark.py
