#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-node=4
#SBATCH --time=00:40:00   # 4 GPUs x 40 min = 160 GPU-min, under the 180 cap
#SBATCH --account=def-liuqy
#SBATCH --partition=debug
#SBATCH --job-name=gasi-wdot-fix
#SBATCH --output=logs/%x-%j.out
#
# Check of the two-stage dot product (src/kernels/gpu/spmat_blas.cu).
#
# The binaries under test come from a clean checkout of HEAD plus that one
# file, so the comparison against the 2026-10-06 build_gpu/bin isolates it:
#   1. same cases as the scaling study (ne=12, 1 and 4 GPUs): seismograms
#      against the old binary's, and the new time per step
#   2. nsys profile of the 1-GPU case: where the device time goes now
#   3. the GASI GPU regression (benchmarks/regression_gasi), run in the
#      checkout's own copy of the directory
set -uo pipefail
module use $HOME/.modules
module load fwi/work cuda
export PATH=$CUDA_HOME/bin:$PATH
export OMP_NUM_THREADS=1
exec 2>&1

# The checkout this ran against (a git worktree of HEAD + the one file) has been
# removed; point FIX_ROOT at any tree with build_gpu/bin to run it again.
FIX_ROOT=${FIX_ROOT:?set FIX_ROOT to a source tree holding build_gpu/bin}
cd "${SLURM_SUBMIT_DIR}"
export GPU_BIN="$FIX_ROOT/build_gpu/bin"
source ./lib.sh
CHECK="$ROOT/benchmarks/regression_gasi/check_gasi.py"

echo "==================== 1. scaling cases with the fixed binary ===================="
for np in 1 4; do
    run_case fix_gpu_ne12_np$np 12 $np gpu 10 || echo "   CASE FAILED: np=$np"
    python3 "$CHECK" cases/strong_gpu_ne12_np$np/out cases/fix_gpu_ne12_np$np/out \
        "ne=12 np=$np: old binary vs fixed" 2e-2 || echo "   CHECK FAILED: np=$np"
    echo "   old: $(grep 'time elapsed' cases/strong_gpu_ne12_np$np/run_gasi.log)"
done

echo "==================== 2. nsys profile, 1 GPU ===================="
d="$SCAL_DIR/profile/fix_gpu1"
rm -rf "$d"; mkdir -p "$d/DATA" "$d/OUTPUT_FILES"; cd "$d"
ln -s "$SCAL_DIR/meshes/ne12" MESH
cp "$ROOT/benchmarks/regression_prem_cube/DATA/"{prem.dat,mesh.yaml} DATA/
cp "$SCAL_DIR/cases/fix_gpu_ne12_np1/DATA/"{source.in,receivers.in} DATA/
gen_config 0.249996 8
GPU1=(mpirun -np 1 --map-by ppr:4:node:PE=4)
"${GPU1[@]}" "$GPU_BIN/xmesh3D" > run_mesh.log 2>&1 || echo "   xmesh3D failed"
"${GPU1[@]}" "$GPU_BIN/xgen_database" > run_db.log 2>&1 || echo "   xgen_database failed"
"${GPU1[@]}" "$GPU_BIN/xfwd_grav0" --gpu_mode > run_grav0.log 2>&1 || echo "   xfwd_grav0 failed"
"${GPU1[@]}" nsys profile -t cuda --sample=none --cpuctxsw=none --stats=false \
    --force-overwrite=true -o gasi "$GPU_BIN/xgasi" --gpu_mode > run_gasi_nsys.log 2>&1 \
    || echo "   profiled xgasi failed"
grep -E "average running time|time elapsed" run_gasi_nsys.log | sed 's/^/      /'
nsys stats --report cuda_gpu_kern_sum --format csv --output gasi gasi.nsys-rep > /dev/null 2>&1
rm -rf OUTPUT_FILES
cd "$SCAL_DIR"

echo "==================== 3. GASI GPU regression, fixed binary ===================="
NP=2 BIN="$GPU_BIN" GPU=1 bash "$FIX_ROOT/benchmarks/regression_gasi/run.sh" \
    || echo "REGRESSION FAILED"
echo "== done"
