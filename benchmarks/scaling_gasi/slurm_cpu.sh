#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=96
#SBATCH --cpus-per-task=1
#SBATCH --gpus-per-node=4   # unused: this cluster has no GPU-less nodes
#SBATCH --time=03:30:00
#SBATCH --account=def-liuqy
# no --partition: the submit filter routes whole-node jobs to compute_full_node
#SBATCH --job-name=gasi-scal-cpu
#SBATCH --output=logs/%x-%j.out
#
# CPU half of the GASI scaling study: one node, 1..96 ranks, one core per rank.
# A failed case is reported and the ladder goes on; collect.py refuses to
# build results.csv from an incomplete set, so nothing is dropped silently.
set -uo pipefail
module use $HOME/.modules
module load fwi/work
export OMP_NUM_THREADS=1
export UCX_VFS_ENABLE=n   # a UCX helper thread segfaulted one case at MPI start-up without it
exec 2>&1

cd "${SLURM_SUBMIT_DIR}"
source ./lib.sh
try() { run_case "$@" || echo "   CASE FAILED: $*"; }

echo "== strong scaling, ne=12, 1..96 ranks"
for np in 96 64 32 16 8 4 2 1; do
    try strong_cpu_ne12_np$np 12 $np cpu 10
done
try rep_cpu_ne12_np96 12 96 cpu 10

echo "== weak scaling, ~5.2k elements per rank"
set -- 1:6 2:8 4:10 8:12 16:15 32:19 64:24 96:27
for pair in "$@"; do
    np=${pair%%:*}; ne=${pair##*:}
    try weak_cpu_ne${ne}_np$np $ne $np cpu 15
done

echo "== strong scaling, ne=18, 16..96 ranks (too slow below that)"
for np in 96 64 32 16; do
    try strong_cpu_ne18_np$np 18 $np cpu 10
done
echo "== done"
