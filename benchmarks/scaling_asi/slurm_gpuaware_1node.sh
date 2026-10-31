#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-node=4
#SBATCH --time=01:30:00
#SBATCH --account=def-liuqy
# no --partition: the submit filter routes whole-node jobs to compute_full_node
#SBATCH --job-name=asi-scal-aware1
#SBATCH --output=logs/%x-%j.out
set -uo pipefail
module use $HOME/.modules
module load fwi/work cuda
export PATH=$CUDA_HOME/bin:$PATH OMP_NUM_THREADS=1 UCX_VFS_ENABLE=n
exec 2>&1
cd "${SLURM_SUBMIT_DIR}"; source ./lib.sh
try() { run_case "$@" || echo "   CASE FAILED: $*"; }
# CUDA-aware MPI build (build_gpu_aware), the points that fit one node.
# First the correctness check: the GASI GPU regression with this build.
echo "== GASI GPU regression with the CUDA-aware build"
NP=2 BIN=$ROOT/build_gpu_aware/bin GPU=1 bash $ROOT/benchmarks/regression_gasi/run.sh > logs/gasi_aware_regression.log 2>&1
echo "   exit $?: $(tail -1 logs/gasi_aware_regression.log)"
grep -E "^==|worst" logs/gasi_aware_regression.log | cut -c1-160 | sed 's/^/      /'
for ne in 112 160; do
    echo "== strong scaling, ne=$ne"
    for np in 4 2 1; do try strong_gpuaware_ne${ne}_np$np $ne $np gpuaware 500; done
done
try rep_gpuaware_ne112_np4 112 4 gpuaware 500
echo "== weak scaling, ~250k elements per GPU"
for pair in 1:76 2:96 4:121; do
    np=${pair%%:*}; ne=${pair##*:}; try weak_gpuaware_ne${ne}_np$np $ne $np gpuaware 500
done
echo "== done"
