#!/bin/bash
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-node=4
#SBATCH --time=00:45:00
#SBATCH --account=def-liuqy
# no --partition: the submit filter routes whole-node jobs to compute_full_node
#SBATCH --job-name=asi-scal-aware4
#SBATCH --output=logs/%x-%j.out
set -uo pipefail
module use $HOME/.modules
module load fwi/work cuda
export PATH=$CUDA_HOME/bin:$PATH OMP_NUM_THREADS=1 UCX_VFS_ENABLE=n
exec 2>&1
cd "${SLURM_SUBMIT_DIR}"; source ./lib.sh
try() { run_case "$@" || echo "   CASE FAILED: $*"; }
# CUDA-aware MPI build, the multi-node points: 8 GPUs on 2 nodes, 16 on 4.
for ne in 112 160; do
    echo "== strong scaling, ne=$ne"
    for np in 16 8; do try strong_gpuaware_ne${ne}_np$np $ne $np gpuaware 500; done
done
echo "== weak scaling, ~250k elements per GPU"
for pair in 8:152 16:192; do
    np=${pair%%:*}; ne=${pair##*:}; try weak_gpuaware_ne${ne}_np$np $ne $np gpuaware 500
done
echo "== done"
