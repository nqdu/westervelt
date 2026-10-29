#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-node=4
#SBATCH --time=00:40:00   # 4 GPUs x 40 min = 160 GPU-min, under the 180 cap
#SBATCH --account=def-liuqy
#SBATCH --partition=debug
#SBATCH --job-name=gasi-wdot-cap
#SBATCH --output=logs/%x-%j.out
#
# Check of the 1024-block grid of the dot product (wdot_blocks() in
# src/kernels/gpu/spmat_blas.cu). bin_before_cap/ holds xgasi and xfwd_grav0 as
# built just before that change (two-stage dot on n/256 blocks); build_gpu/bin
# is the same tree with it. Each case runs with both, back to back on the same
# node, and the seismograms are compared; then the GASI GPU regression.
set -uo pipefail
module use $HOME/.modules
module load fwi/work cuda
export PATH=$CUDA_HOME/bin:$PATH
export OMP_NUM_THREADS=1
export UCX_VFS_ENABLE=n
exec 2>&1

cd "${SLURM_SUBMIT_DIR}"
export GPU_BIN="$PWD/bin_before_cap"
source ./lib.sh
CHECK="$ROOT/benchmarks/regression_gasi/check_gasi.py"

pair() {   # $1 = tag, $2 = NE, $3 = NP
    run_case capold_$1 $2 $3 gpu 10 || echo "   CASE FAILED: old $1"
    run_case capnew_$1 $2 $3 gpufix 10 || echo "   CASE FAILED: new $1"
    python3 "$CHECK" cases/capold_$1/out cases/capnew_$1/out "$1: before vs 1024 blocks" 2e-2 \
        || echo "   CHECK FAILED: $1"
}
for c in 12:1 12:4 18:1 18:4 24:1 24:4; do
    ne=${c%%:*}; np=${c##*:}
    pair ne${ne}_np$np $ne $np
done
# the small cases again, for the run-to-run spread
pair ne12_np1_rep 12 1
pair ne12_np4_rep 12 4

echo "==================== GASI GPU regression ===================="
NP=2 BIN="$ROOT/build_gpu/bin" GPU=1 bash "$ROOT/benchmarks/regression_gasi/run.sh" \
    || echo "REGRESSION FAILED"
echo "== done"
