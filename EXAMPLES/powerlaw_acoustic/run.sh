#!/bin/bash
# Power-law fluid through xfwd_ac: measured alpha(f), c_p(f) against
# Westervelt.pdf (7)-(8). Three runs (lossless, y0 = 1.5, y0 = 1.0), then
# benchmark.py check.
#
#   ./run.sh [nprocs] [bindir]
set -euo pipefail

nprocs=${1:-1}
bindir=$(realpath "${2:-../../bin}")
here=$(cd "$(dirname "$0")" && pwd)
cd "$here"

python3 benchmark.py setup
for case in lossless y1.5 y1.0; do
    (
        cd "run_$case"
        mpirun -np "$nprocs" "$bindir/xmesh3D"       > OUTPUT_FILES/mesh.log
        mpirun -np "$nprocs" "$bindir/xgen_database" > OUTPUT_FILES/database.log
        mpirun -np "$nprocs" "$bindir/xfwd_ac"       > OUTPUT_FILES/solver.log
    )
    echo "run_$case done"
done
python3 benchmark.py check
