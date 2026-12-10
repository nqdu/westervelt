#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=64
#SBATCH --cpus-per-task=1
#SBATCH --mem=96G
#SBATCH --gpus-per-node=nvidia_h100_80gb_hbm3_1g.10gb:1
#SBATCH --time=00:30:00
#SBATCH --account=rrg-liuqy
#SBATCH --job-name=asi-r2-trace-cpu
#SBATCH --output=logs/%x-%j.out
#
# Follow-up to asi-r2-prof: is the 64-rank loss the two-phase imbalance?
# An ASI step has two halo syncs, fluid then solid, so a fluid-heavy rank is
# slow in one phase and a solid-heavy rank in the other. Per-Startall traces
# (mpi_trace_<rank>.txt) give each rank's compute in each phase. FTZ/DAZ
# preloaded as in profile_r2 (diagnostic only). Into trace_r2/.
set -uo pipefail
exec 2>&1
cd "${SLURM_SUBMIT_DIR}"
export CASES_DIR=$PWD/trace_r2
source rorqual/env.sh
export ASI_PRELOAD="$BUILD_SCAL/tools/libmpi_timer_trace.so:$FTZ_LIB" MPI_TIMER_TRACE=1

try trace_cpu_ne132_np64 132 64 cpu 500
try trace_cpu_ne64_np64 64 64 cpu 500
echo "== done $(date)"
