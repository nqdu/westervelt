#!/bin/bash
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-node=4
#SBATCH --time=02:00:00
#SBATCH --account=def-liuqy
# no --partition: the submit filter routes whole-node jobs to compute_full_node
#SBATCH --job-name=gasi-scal-gpu4
#SBATCH --output=logs/%x-%j.out
#
# GPU half of the GASI scaling study, the multi-node points: 8 GPUs on 2 nodes
# and 16 on 4, one MPI rank per GPU. lib.sh maps ranks 4 per node, so an 8-rank
# case fills the first two nodes of this allocation and leaves the others idle.
set -uo pipefail
module use $HOME/.modules
module load fwi/work cuda
export PATH=$CUDA_HOME/bin:$PATH
export OMP_NUM_THREADS=1
exec 2>&1

cd "${SLURM_SUBMIT_DIR}"
source ./lib.sh
try() { run_case "$@" || echo "   CASE FAILED: $*"; }

echo "== strong scaling, ne=12"
for np in 16 8; do
    try strong_gpu_ne12_np$np 12 $np gpu 10
done

echo "== strong scaling, ne=18"
for np in 16 8; do
    try strong_gpu_ne18_np$np 18 $np gpu 10
done

echo "== weak scaling, ~41k elements per GPU"
set -- 8:24 16:30
for pair in "$@"; do
    np=${pair%%:*}; ne=${pair##*:}
    try weak_gpu_ne${ne}_np$np $ne $np gpu 15
done
echo "== done"
