#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-node=4
# 4 GPUs x 40 min = 160 GPU-minutes; the debug QOS caps a job at 180
#SBATCH --time=00:40:00
#SBATCH --account=def-liuqy
#SBATCH --partition=debug
#SBATCH --job-name=wsem-grav-gpu
#SBATCH --output=%x-%j.out
#
# GPU validation of the gravity solver and the GASI coupling.
#
# The oracle is the CPU build, not a stored file: both are run here from the
# same mesh so the comparison cannot drift. The check is tolerance based rather
# than bit-exact on purpose -- the GPU kernels assemble shared nodes with
# atomicAdd, so the summation order is not fixed and even two GPU runs do not
# agree bit-for-bit. tools/wsem/compare_gravity_ref.py carries the per-field
# budgets and the reasoning behind them.
#
#   A. reference stage, CPU vs GPU at 1 rank   -- do the kernels compute Eq. 66-76
#   B. reference stage, GPU at 2 and 4 ranks   -- halo + multi-GPU
#   C. check_gravity.py on the GPU run         -- the physics thresholds still hold
#   D. GASI Omega=0,G=0 == ASI on GPU          -- the coupling forces
set -e
module use $HOME/.modules
module load fwi/work cuda
export PATH=$CUDA_HOME/bin:$PATH
export OMP_NUM_THREADS=1
exec 2>&1

ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
CPU_BIN="$ROOT/bin"
GPU_BIN="$ROOT/build_gpu/bin"
RUN=/scratch/nqdu/grav_gpu
CASE="$ROOT/EXAMPLES/global_infinite_gravity"

nvidia-smi --query-gpu=index,name,memory.total --format=csv || true
echo

rm -rf "$RUN"; mkdir -p "$RUN"; cd "$RUN"
cp -r "$CASE/DATA" .
cp "$CASE"/external_*.dat .
mkdir -p OUTPUT_FILES

fail=0

# ---------------------------------------------------------------- A + B ----
for NP in 1 2 4; do
    echo "===================== reference stage, NP=$NP ====================="
    mpirun -np $NP "$CPU_BIN/xmesh3D"       > mesh_$NP.log
    mpirun -np $NP "$CPU_BIN/xgen_database" > db_$NP.log

    echo "--- CPU ---"
    mpirun -np $NP "$CPU_BIN/xfwd_grav0" > cpu_$NP.log
    grep -E "iterations|hydrostatic|WARNING" cpu_$NP.log || true
    cp OUTPUT_FILES/gravity_field_inf.h5 ref_cpu_$NP.h5

    echo "--- GPU (run 1) ---"
    mpirun -np $NP "$GPU_BIN/xfwd_grav0" --gpu_mode > gpu_$NP.log
    grep -E "iterations|hydrostatic|WARNING" gpu_$NP.log || true
    cp OUTPUT_FILES/gravity_field_inf.h5 ref_gpu_$NP.h5

    # A second identical GPU run measures the determinism floor AT THIS RANK
    # COUNT. The floor is rank dependent -- at NP>1 it carries the MPI reduction
    # order and the halo on top of one GPU's atomics -- so judging NP=4 against
    # a floor measured at NP=1 is comparing against the wrong scale.
    echo "--- GPU (run 2, determinism floor) ---"
    mpirun -np $NP "$GPU_BIN/xfwd_grav0" --gpu_mode > gpu2_$NP.log
    cp OUTPUT_FILES/gravity_field_inf.h5 ref_gpu2_$NP.h5

    echo "--- CPU vs GPU, against the NP=$NP floor ---"
    python3 "$ROOT/tools/wsem/compare_gravity_ref.py" \
        ref_cpu_$NP.h5 ref_gpu_$NP.h5 \
        --floor-a ref_gpu_$NP.h5 --floor-b ref_gpu2_$NP.h5 \
        --label-a CPU --label-b GPU || fail=1

    echo "--- check_gravity.py on the GPU run ---"
    python3 "$ROOT/tools/wsem/check_gravity.py" | tail -6 || fail=1
    echo
done

# ------------------------------------------------------------------- D -----
echo "===================== GASI on GPU ====================="
cd "$ROOT"
# the mesher/database stages run on GPU too, so BIN points at the GPU tree
NP=2 BIN="$GPU_BIN" GPU=1 bash benchmarks/regression_gasi/run.sh || fail=1

# ------------------------------------------------------------------- F -----
echo
echo "===================== compute-sanitizer ====================="
export CUDA_LAUNCH_BLOCKING=1
compute-sanitizer --tool memcheck "$GPU_BIN/xfwd_grav0" --gpu_mode > san.log 2>&1 || true
unset CUDA_LAUNCH_BLOCKING
grep -E "^========= (Invalid|Program hit|Address|Host Frame:|.*by thread)" san.log | head -40
grep -E "ERROR SUMMARY" san.log

echo
echo "======================== SUMMARY ========================"
if [ "$fail" -eq 0 ]; then echo "slurm_gravity_gpu: OK"; else echo "slurm_gravity_gpu: FAILED"; fi
echo "run dir: $RUN"
exit $fail
