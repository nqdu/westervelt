#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-node=4
#SBATCH --time=03:00:00
#SBATCH --account=def-liuqy
# no --partition: the submit filter routes whole-node jobs to compute_full_node
#SBATCH --job-name=gasi-scal-gpu1
#SBATCH --output=logs/%x-%j.out
#
# GPU half of the GASI scaling study, the points that fit one node: 1, 2 and 4
# H100s, one MPI rank per GPU. The 8- and 16-GPU points are in
# slurm_gpu_multinode.sh.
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
for np in 4 2 1; do
    try strong_gpu_ne12_np$np 12 $np gpu 10
done
try rep_gpu_ne12_np4 12 4 gpu 10

echo "== weak scaling, ~41k elements per GPU"
set -- 1:12 2:15 4:19
for pair in "$@"; do
    np=${pair%%:*}; ne=${pair##*:}
    try weak_gpu_ne${ne}_np$np $ne $np gpu 15
done

echo "== strong scaling, ne=18"
for np in 4 2 1; do
    try strong_gpu_ne18_np$np 18 $np gpu 10
done
echo "== done"
