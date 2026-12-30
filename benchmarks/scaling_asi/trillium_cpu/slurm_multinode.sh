#!/bin/bash
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=192
#SBATCH --cpus-per-task=1
#SBATCH --time=01:30:00
#SBATCH --account=rrg-liuqy
#SBATCH --job-name=asi-trillium-multinode
#SBATCH --output=logs/%x-%j.out
#
# Trillium CPU, 2 and 4 nodes (InfiniBand). Weak and strong continued past one
# node (384 = 2 full nodes, 768 = 4), and the spread_* cases: the same rank
# count as a full or half node, spread over more nodes, so that each rank gets
# more memory bandwidth while the decomposition and its halo stay the same.
# Names: s<sockets per node>n<nodes>.
set -uo pipefail
module use $HOME/.modules
module load fwi/work
export OMP_NUM_THREADS=1 UCX_VFS_ENABLE=n
exec 2>&1
HERE="${SLURM_SUBMIT_DIR}"
# partition weights of the results kept here, not the present defaults (solid 16, PML x3.0,
# discon x1.2 fluid-solid only), see ../../partition_weights/README.md
export CASES_DIR="$HERE/cases"
cd "$HERE/.."; source ./lib.sh
try() { run_case "$@" || echo "   CASE FAILED: $*"; }

echo "== weak scaling, ~10k elements per rank, full nodes"
try weak_cpu_ne189_np384 189 384 cpu 500
try weak_cpu_ne239_np768 239 768 cpu 500
echo "== strong scaling, full nodes"
for np in 384 768; do try strong_cpu_ne112_np$np 112 $np cpu 500; done
try strong_cpu_ne56_np384 56 384 cpu 500
echo "== same rank counts, spread over more nodes"
CPU_MAP="--map-by ppr:24:socket --bind-to core" try spread_cpu_ne120_np96_s2n2 120 96 cpu 500
CPU_MAP="--map-by ppr:12:socket --bind-to core" try spread_cpu_ne120_np96_s2n4 120 96 cpu 500
CPU_MAP="--map-by ppr:48:socket --bind-to core" try spread_cpu_ne151_np192_s2n2 151 192 cpu 500
CPU_MAP="--map-by ppr:24:socket --bind-to core" try spread_cpu_ne151_np192_s2n4 151 192 cpu 500
CPU_MAP="--map-by ppr:12:socket --bind-to core" try spread_cpu_ne56_np96_s2n4 56 96 cpu 500
echo "== done"
