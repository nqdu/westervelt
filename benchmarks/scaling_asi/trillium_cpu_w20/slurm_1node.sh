#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=192
#SBATCH --cpus-per-task=1
#SBATCH --time=03:00:00
#SBATCH --account=rrg-liuqy
#SBATCH --job-name=asiw20-trillium-1node
#SBATCH --output=logs/%x-%j.out
#
# Trillium CPU node (2 x 96-core EPYC 9655), one core per rank. Strong on 100k
# elements (1..192 ranks) and on 803k (16..192); weak at ~10k elements/rank
# (1..192). The spread_* cases put 96 ranks on both sockets (48 each) instead
# of packing them onto socket 0, the default with --bind-to core.
set -uo pipefail
module use $HOME/.modules
module load fwi/work
export OMP_NUM_THREADS=1
exec 2>&1
HERE="${SLURM_SUBMIT_DIR}"
export CASES_DIR="$HERE/cases"
# solid partition weight 20 instead of 40 (solid:fluid 2 instead of 4): a build
# of metis_interface.cpp with that one change, see README.md
export CPU_BIN=/scratch/nqdu/westervelt/build_w20/bin
cd "$HERE/.."; source ./lib.sh
try() { run_case "$@" || echo "   CASE FAILED: $*"; }

echo "== strong scaling, ne=56 (100k elements)"
for np in 192 128 96 64 32 16 8 4 2 1; do try strong_cpu_ne56_np$np 56 $np cpu 500; done
try rep_cpu_ne56_np192 56 192 cpu 500
echo "== strong scaling, ne=112 (803k elements), 16..192 ranks"
for np in 192 128 96 64 32 16; do try strong_cpu_ne112_np$np 112 $np cpu 500; done
echo "== weak scaling, ~10k elements per rank"
for pair in 1:26 2:33 4:41 8:52 16:66 32:83 64:104 96:120 128:132 192:151; do
    np=${pair%%:*}; ne=${pair##*:}; try weak_cpu_ne${ne}_np$np $ne $np cpu 500
done
echo "== 96 ranks over both sockets"
CPU_MAP="--map-by ppr:48:socket --bind-to core" try spread_cpu_ne120_np96_s2n1 120 96 cpu 500
CPU_MAP="--map-by ppr:48:socket --bind-to core" try spread_cpu_ne56_np96_s2n1 56 96 cpu 500
echo "== done"
