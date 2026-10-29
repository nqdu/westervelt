#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=96
#SBATCH --cpus-per-task=1
#SBATCH --gpus-per-node=4
#SBATCH --time=02:30:00
#SBATCH --account=def-liuqy
# no --partition: the submit filter routes whole-node jobs to compute_full_node
#SBATCH --job-name=asi-scal-cpu
#SBATCH --output=logs/%x-%j.out
#
# CPU half: one node, one core per rank. Strong on 100k elements (1..96 ranks)
# and on the 803k mesh the GPUs also run (16..96); weak at ~10k elements/rank.
set -uo pipefail
module use $HOME/.modules
module load fwi/work cuda
export PATH=$CUDA_HOME/bin:$PATH OMP_NUM_THREADS=1 UCX_VFS_ENABLE=n
exec 2>&1
cd "${SLURM_SUBMIT_DIR}"; source ./lib.sh
try() { run_case "$@" || echo "   CASE FAILED: $*"; }

echo "== strong scaling, ne=56 (100k elements)"
for np in 96 64 32 16 8 4 2 1; do try strong_cpu_ne56_np$np 56 $np cpu 500; done
try rep_cpu_ne56_np96 56 96 cpu 500
echo "== strong scaling, ne=112 (803k elements), 16..96 ranks"
for np in 96 64 32 16; do try strong_cpu_ne112_np$np 112 $np cpu 500; done
echo "== weak scaling, ~10k elements per rank"
for pair in 1:26 2:33 4:41 8:52 16:66 32:83 64:104 96:120; do
    np=${pair%%:*}; ne=${pair##*:}; try weak_cpu_ne${ne}_np$np $ne $np cpu 500
done
echo "== done"
