#!/bin/bash
# Heat point source benchmark: mesh -> database -> forward heat run.
#
#   ./step1_run.sh [nprocs] [--gpu_mode]
#
# The mesh is partitioned for nprocs, so xfwd_heat must run with the same count.
set -e

nprocs=${1:-1}
shift || true
bin=../../bin

mkdir -p OUTPUT_FILES

mpirun -np $nprocs $bin/xmesh3D
mpirun -np $nprocs $bin/xgen_database
mpirun -np $nprocs $bin/xfwd_heat "$@"

echo
echo "done. now run:  python3 step2_benchmark.py"
