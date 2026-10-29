#!/bin/bash
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-node=4
#SBATCH --time=00:45:00
#SBATCH --account=def-liuqy
#SBATCH --job-name=gasi-scal-gpu-4node
#SBATCH --output=logs/%x-%j.out
# no --partition: the submit filter routes whole-node jobs to compute_full_node
#
# The GPU half of the scaling study again, with the two-stage dot product
# (backend "gpufix", see lib.sh). Same meshes, rank counts and step counts as
# slurm_gpu_1node.sh + slurm_gpu_multinode.sh, so every point has a "before";
# plus a 321k-element strong-scaling mesh that was out of reach before.
set -uo pipefail
module use $HOME/.modules
module load fwi/work cuda
export PATH=$CUDA_HOME/bin:$PATH
export OMP_NUM_THREADS=1
export UCX_VFS_ENABLE=n
exec 2>&1

cd "${SLURM_SUBMIT_DIR}"
source ./lib.sh
try() { run_case "$@" || echo "   CASE FAILED: $*"; }

# 8 and 16 GPUs (2 and 4 nodes); the 1-4 GPU points are in slurm_gpu_1node_fix.sh
for ne in 12 18 24; do
    echo "== strong scaling, ne=$ne"
    for np in 16 8; do
        try strong_gpufix_ne${ne}_np$np $ne $np gpufix 10
    done
done

echo "== weak scaling, ~41k elements per GPU"
set -- 8:24 16:30
for pair in "$@"; do
    np=${pair%%:*}; ne=${pair##*:}
    try weak_gpufix_ne${ne}_np$np $ne $np gpufix 15
done
echo "== done"
