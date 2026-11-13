#!/bin/bash
#
# typhoon_cart -- end-to-end driver.
#
#   ./run.sh [NPROC] [--gpu_mode]
#
# The BC_FIELD files are PARTITION DEPENDENT (which rank owns a free-surface
# face, and the order within a rank, both come from METIS), so they are
# regenerated whenever NPROC changes. A stale set is caught by the solver --
# BCManager checks the exact byte count -- but regenerating is cheaper than
# reading the error.
set -euo pipefail

NPROC=${1:-4}
shift || true
SOLVER_ARGS=("$@")

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"

# gcc/OpenMPI/HDF5 + the python that has h5py, numpy and matplotlib
module add fwi/work 2>/dev/null || true

STAMP=".nproc"
mkdir -p OUTPUT_FILES

echo "=== 1/5  model (interfaces + tomography, with the Q taper) ==="
python3 DATA/mesh_files/make_model.py

echo
echo "=== 2/5  xmesh3D on $NPROC rank(s) ==="
mpirun -np "$NPROC" ./bin/xmesh3D | tail -n 25

echo
echo "=== 3/5  xgen_database ==="
# A "WARNING: attenuation is not tapered out before the PML" here means the Q
# taper did not reach the absorbing layer; --check asserts the same thing.
mpirun -np "$NPROC" ./bin/xgen_database | tail -n 12
python3 DATA/mesh_files/make_model.py --check

echo
echo "=== 4/5  typhoon load on the prescribed free surface ==="
# the files also depend on nstep, dt and the time scheme (RK writes one record
# per stage, at the stage times), so those are part of the stamp too
KEY="$NPROC $(python3 wind_field/make_bc_fields.py --key)"
if [[ ! -f "$STAMP" ]] || [[ "$(cat "$STAMP")" != "$KEY" ]] || [[ ! -d BC_FIELD ]]; then
    rm -rf BC_FIELD
    python3 wind_field/make_bc_fields.py
    echo "$KEY" > "$STAMP"
else
    echo "BC_FIELD already built for $NPROC rank(s) and this time stepping, reusing it"
fi

echo
echo "=== 5/5  xasi ${SOLVER_ARGS[*]:-} ==="
mpirun -np "$NPROC" ./bin/xasi ${SOLVER_ARGS[@]+"${SOLVER_ARGS[@]}"}

echo
echo "=== checks ==="
python3 check_typhoon.py
