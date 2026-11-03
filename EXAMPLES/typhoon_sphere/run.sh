#!/bin/bash
#
# typhoon_sphere -- the typhoon_cart model bent onto a sphere.
#
#   ./run.sh [NPROC] [--gpu_mode]
#
# REQUIRES a -DWSEM_USE_CURVSYS=ON build, which xcube2sph refuses to run without (and
# which forces the 27-node quadratic elements it needs):
#
#   cmake -S . -B build_curv -DCMAKE_BUILD_TYPE=Release -DWSEM_USE_CURVSYS=ON \
#         -DEXECUTABLE_OUTPUT_PATH=$PWD/build_curv/bin && cmake --build build_curv -j
#
# ./bin points at build_curv/bin for exactly that reason. Override with BIN=...
#
# The one extra stage against typhoon_cart is xcube2sph, and it runs AFTER
# xgen_database: the tomography is interpolated in the cube coordinates the
# files are written in, and only then is the mesh deformed.
set -euo pipefail

NPROC=${1:-4}
shift || true
SOLVER_ARGS=("$@")

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"
BIN=${BIN:-./bin}

module add fwi/work 2>/dev/null || true

STAMP=".nproc"
mkdir -p OUTPUT_FILES

echo "=== 1/6  model (interfaces, tomography with the Q taper, receivers) ==="
# The receivers come out in geocentric coordinates here, because config.yaml has
# cube2sph.enabled: true -- the solver locates them on the deformed mesh.
python3 DATA/mesh_files/make_model.py

echo
echo "=== 2/6  xmesh3D on $NPROC rank(s) ==="
mpirun -np "$NPROC" "$BIN/xmesh3D" | tail -n 25

echo
echo "=== 3/6  xgen_database (in cube coordinates) ==="
mpirun -np "$NPROC" "$BIN/xgen_database" | tail -n 12
python3 DATA/mesh_files/make_model.py --check

echo
echo "=== 4/6  xcube2sph: bend the mesh onto the sphere ==="
mpirun -np "$NPROC" "$BIN/xcube2sph" | tail -n 20

echo
echo "=== 5/6  typhoon load on the (now radial) free surface ==="
# Must run AFTER xcube2sph: the face coordinates and normals it reads out of
# mesh.h5 are the deformed ones, and make_bc_fields.py inverts the map to place
# the storm at the same spot in the chunk as in the Cartesian case.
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
echo "=== 6/6  xasi ${SOLVER_ARGS[*]:-} ==="
rm -f OUTPUT_FILES/seismograms_*.h5
mpirun -np "$NPROC" "$BIN/xasi" ${SOLVER_ARGS[@]+"${SOLVER_ARGS[@]}"}

echo
echo "=== checks ==="
python3 check_typhoon.py
