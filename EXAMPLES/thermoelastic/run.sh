#!/bin/bash
# Thermoelastic (TASI) forward run, docs/theory/heat.pdf.
#
#   ./run.sh [nprocs]
#
# Builds the mesh and the material database, then runs xtasi once with the deck
# as it stands. benchmark.py re-runs xtasi at several values of the thermal expansion alpha
# and compares them; run this first to confirm the deck itself is sound.
set -e

nprocs=${1:-1}
bin=../../bin

mkdir -p OUTPUT_FILES

mpirun -np $nprocs $bin/xmesh3D
mpirun -np $nprocs $bin/xgen_database
mpirun -np $nprocs $bin/xtasi

echo
echo "done. now run:  python3 benchmark.py"
