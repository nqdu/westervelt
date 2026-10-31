#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-node=4
#SBATCH --time=02:00:00
#SBATCH --account=def-liuqy
# no --partition: the submit filter routes whole-node jobs to compute_full_node
#SBATCH --job-name=asi-scal-gpu1
#SBATCH --output=logs/%x-%j.out
#
# GPU half, the points that fit one node: 1, 2 and 4 H100s, one rank per GPU.
set -uo pipefail
module use $HOME/.modules
module load fwi/work cuda
export PATH=$CUDA_HOME/bin:$PATH OMP_NUM_THREADS=1 UCX_VFS_ENABLE=n
exec 2>&1
cd "${SLURM_SUBMIT_DIR}"; source ./lib.sh
try() { run_case "$@" || echo "   CASE FAILED: $*"; }

for ne in 112 160; do
    echo "== strong scaling, ne=$ne"
    for np in 4 2 1; do try strong_gpu_ne${ne}_np$np $ne $np gpu 500; done
done
try rep_gpu_ne112_np4 112 4 gpu 500
echo "== weak scaling, ~250k elements per GPU"
for pair in 1:76 2:96 4:121; do
    np=${pair%%:*}; ne=${pair##*:}; try weak_gpu_ne${ne}_np$np $ne $np gpu 500
done
echo "== done"
