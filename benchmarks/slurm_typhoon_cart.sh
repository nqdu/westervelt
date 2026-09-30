#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-node=4
#SBATCH --time=00:25:00   # 4 GPUs x 25 min = 100 GPU-min, under the 180 cap
#SBATCH --account=def-liuqy
#SBATCH --partition=debug
#SBATCH --job-name=wsem-typhoon
#SBATCH --output=%x-%j.out
#
# EXAMPLES/typhoon_cart on CPU and GPU: same partition, same boundary fields.
#
# The example is an ASI run whose free surface is DRIVEN -- a Holland tropical
# cyclone enters as a prescribed pressure on the sea surface (Dirichlet on chi)
# and a prescribed traction on the land (Neumann). Beyond "does it run", this
# job tests:
#
#   1. the Q taper reaches the PML          -- make_model.py --check
#   2. the fluid halo survives a partition that cuts the coastline -- the
#      count assertion in PhysicsHalo::build aborts if it does not
#   3. the physics                          -- check_typhoon.py
#   4. CPU and GPU agree on the driven-boundary path at the same NPROC
#
# The mesh, database and BC_FIELD are CPU-only work and are reused if they are
# already there for this NPROC, so the GPU allocation is spent on the solvers.
# Set FORCE=1 to rebuild them.
set -euo pipefail   # pipefail matters: a solver piped into `tail` would
                    # otherwise report tail's exit status and a crash would
                    # sail past set -e, leaving the checks to pass on the
                    # PREVIOUS run's seismograms.
module use $HOME/.modules
module load fwi/work cuda
export PATH=$CUDA_HOME/bin:$PATH
export OMP_NUM_THREADS=1
exec 2>&1

ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
CASE="$ROOT/EXAMPLES/typhoon_cart"
CPU_BIN="$ROOT/bin"          # the CPU tree installs into the repo-root bin/
GPU_BIN="$ROOT/build_gpu/bin"
NP=${NP:-4}
FORCE=${FORCE:-0}

cd "$CASE"

if [ "$FORCE" = "1" ] || [ ! -f OUTPUT_FILES/database.h5 ] || \
   [ ! -f .nproc ] || [ "$(cat .nproc)" != "$NP" ]; then
    echo "===================== model + mesh + database (NP=$NP) ====================="
    python3 DATA/mesh_files/make_model.py
    mpirun -np $NP "$CPU_BIN/xmesh3D"       | tail -n 20
    mpirun -np $NP "$CPU_BIN/xgen_database" | tail -n 10
    echo
    echo "===================== typhoon load on the free surface ====================="
    rm -rf BC_FIELD
    python3 wind_field/make_bc_fields.py
    echo "$NP" > .nproc
else
    echo "reusing the mesh, database and BC_FIELD already built for NP=$NP"
fi

echo
echo "===================== Q taper audit ====================="
python3 DATA/mesh_files/make_model.py --check

# Delete the previous run's seismograms before every solver call. Without this
# a solver that fails to launch leaves the old files in place and check_typhoon
# happily validates them -- which is exactly what happened the first time.
run_solver () {
    local label="$1"; shift
    rm -f OUTPUT_FILES/seismograms_*.h5
    echo "--- $label ---"
    local log="OUTPUT_FILES/run_${label}.log"
    time mpirun -np $NP "$@" > "$log" 2>&1
    tail -n 12 "$log"
    for f in OUTPUT_FILES/seismograms_el.h5 OUTPUT_FILES/seismograms_ac.h5; do
        [ -f "$f" ] || { echo "$label: $f was not written"; exit 1; }
    done
}

echo
echo "===================== xasi on CPU ====================="
run_solver cpu "$CPU_BIN/xasi"
python3 check_typhoon.py
rm -rf OUTPUT_FILES_CPU && mkdir -p OUTPUT_FILES_CPU
cp OUTPUT_FILES/seismograms_*.h5 OUTPUT_FILES_CPU/

echo
echo "===================== xasi on GPU ====================="
run_solver gpu "$GPU_BIN/xasi" --gpu_mode
# Not fatal: check A (the prescribed pressure at the hydrophone) currently fails
# on GPU while every displacement check passes -- see the "CPU vs GPU" note in
# EXAMPLES/typhoon_cart/README.md. Letting it abort here would hide the
# comparison below, which is the number that says how far apart the two are.
GPU_CHECKS=0
python3 check_typhoon.py || GPU_CHECKS=$?

echo
echo "===================== CPU vs GPU ====================="
python3 check_typhoon.py --compare OUTPUT_FILES_CPU || true

echo
if [ "$GPU_CHECKS" != "0" ]; then
    echo "NOTE: the GPU physics checks did not all pass (see above)."
fi
echo "DONE"
