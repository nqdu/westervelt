#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=192
#SBATCH --cpus-per-task=1
#SBATCH --time=01:00:00
#SBATCH --account=rrg-liuqy
#SBATCH --partition=debug
#SBATCH --job-name=asi-trillium-profile
#SBATCH --output=logs/%x-%j.out
#
# Why per-rank cost grows inside one node: perf on the weak cases (~10k
# elements per rank). The EPYC 9655 has 24 chiplets (CCDs) of 8 cores sharing
# one 32 MB L3; packed placement fills one chiplet at a time, "l3" puts one
# rank per chiplet. Compare kernel IPC (contention) and MPI time (waiting).
#
#   sbatch slurm_profile.sh [cases-subdir] [cpu-bin-dir]
# e.g. sbatch slurm_profile.sh cases_w20 $ROOT/build_w20/bin (see ../../trillium_cpu_w40/profile)
# other partition weights (sbatch here does not pass the environment through)
set -uo pipefail
module use $HOME/.modules
module load fwi/work
export OMP_NUM_THREADS=1 UCX_VFS_ENABLE=n
exec 2>&1
HERE="${SLURM_SUBMIT_DIR}"
export CASES_DIR="$HERE/${1:-cases}" ASI_WRAP="$HERE/perf_wrap.sh"
[ -n "${2:-}" ] && export CPU_BIN="$2"
echo "cases in $CASES_DIR, binaries from ${CPU_BIN:-default}"
cd "$HERE/../.."; source ./lib.sh
try() { run_case "$@" || echo "   CASE FAILED: $*"; }
L3="--map-by ppr:1:l3cache --bind-to core"

try prof_ne26_np1_packed      26   1 cpu 500
try prof_ne52_np8_packed      52   8 cpu 500
CPU_MAP="$L3" try prof_ne52_np8_l3   52   8 cpu 500
try prof_ne75_np24_packed     75  24 cpu 500
CPU_MAP="$L3" try prof_ne75_np24_l3  75  24 cpu 500
try prof_ne104_np64_packed   104  64 cpu 500
try prof_ne151_np192_packed  151 192 cpu 500
echo "== done"
