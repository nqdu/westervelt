#!/bin/bash
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=192
#SBATCH --cpus-per-task=1
#SBATCH --time=01:00:00
#SBATCH --account=rrg-liuqy
#SBATCH --job-name=el-trillium-multinode
#SBATCH --output=logs/%x-%j.out
#
# Trillium CPU, full nodes: weak and strong continued to 384 (2 nodes) and 768
# ranks (4 nodes).
set -uo pipefail
module use $HOME/.modules
module load fwi/work
export OMP_NUM_THREADS=1 UCX_VFS_ENABLE=n
exec 2>&1
# partition weights of the results kept here, not the present defaults (solid 16, PML x3.0,
# discon x1.2 fluid-solid only), see ../../partition_weights/README.md
export CASES_DIR="${SLURM_SUBMIT_DIR}/cases"; cd "${SLURM_SUBMIT_DIR}/.."; source ./lib.sh
try() { run_case "$@" || echo "   CASE FAILED: $*"; }

echo "== weak scaling, ~10k elements per rank, full nodes"
try weak_cpu_ne189_np384 189 384 500
try weak_cpu_ne239_np768 239 768 500
echo "== strong scaling, full nodes"
for np in 384 768; do try strong_cpu_ne112_np$np 112 $np 500; done
try strong_cpu_ne56_np384 56 384 500
echo "== done"
