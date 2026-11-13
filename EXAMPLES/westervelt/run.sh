#!/bin/bash
# Westervelt plane wave: harmonics of a finite-amplitude wave against Fubini
# (lossless) and Mendousse (y0 = 2), plus a fine 1-D reference of the same PDE,
# 4 ranks against 1, and rescaled units against unit scaling. See benchmark.py.
#
#   ./run.sh [bindir]
set -euo pipefail

bindir=$(realpath "${1:-../../bin}")
here=$(cd "$(dirname "$0")" && pwd)
cd "$here"

python3 benchmark.py setup
for case in lossless lossless_np4 lossless_scaled lossy; do
    np=1; [ "$case" = lossless_np4 ] && np=4
    (
        cd "run_$case"
        # mesh.yaml carries no rank count: the partition is the mpirun size
        mpirun -np "$np" "$bindir/xmesh3D"       > OUTPUT_FILES/mesh.log
        python3 ../make_bc.py .                  > OUTPUT_FILES/bc.log
        mpirun -np "$np" "$bindir/xgen_database" > OUTPUT_FILES/database.log
        mpirun -np "$np" "$bindir/xwestervelt"   > OUTPUT_FILES/solver.log
    )
    echo "run_$case done"
done
python3 benchmark.py check
