#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=192
#SBATCH --cpus-per-task=1
#SBATCH --time=03:00:00
#SBATCH --account=rrg-liuqy
#SBATCH --job-name=el-trillium-1node
#SBATCH --output=logs/%x-%j.out
#
# Trillium CPU node (2 x 96-core EPYC 9655), one core per rank, packed
# (--bind-to core). Same meshes and rank counts as scaling_asi/trillium_cpu:
# strong on 100k elements (1..192) and 803k (16..192), weak at ~10k per rank.
set -uo pipefail
module use $HOME/.modules
module load fwi/work
export OMP_NUM_THREADS=1 UCX_VFS_ENABLE=n
exec 2>&1
# partition weights of the results kept here, not the present defaults (solid 16, PML x3.0,
# discon x1.2 fluid-solid only), see ../../partition_weights/README.md
export CASES_DIR="${SLURM_SUBMIT_DIR}/cases"; cd "${SLURM_SUBMIT_DIR}/.."; source ./lib.sh
try() { run_case "$@" || echo "   CASE FAILED: $*"; }

echo "== strong scaling, ne=56 (100k elements)"
for np in 192 128 96 64 32 16 8 4 2 1; do try strong_cpu_ne56_np$np 56 $np 500; done
try rep_cpu_ne56_np192 56 192 500
echo "== strong scaling, ne=112 (803k elements), 16..192 ranks"
for np in 192 128 96 64 32 16; do try strong_cpu_ne112_np$np 112 $np 500; done
echo "== weak scaling, ~10k elements per rank"
for pair in 1:26 2:33 4:41 8:52 16:66 32:83 64:104 96:120 128:132 192:151; do
    np=${pair%%:*}; ne=${pair##*:}; try weak_cpu_ne${ne}_np$np $ne $np 500
done
echo "== done"
