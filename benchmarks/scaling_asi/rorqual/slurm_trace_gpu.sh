#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=4
#SBATCH --mem=120G
#SBATCH --gpus-per-node=h100:4
#SBATCH --time=00:30:00
#SBATCH --account=rrg-liuqy
#SBATCH --job-name=asi-r2-trace-gpu
#SBATCH --output=logs/%x-%j.out
#
# Follow-up to asi-r2-gpu1: in every multi-GPU run one rank computes ~0.3 s
# (ne128) / ~1.2 s (ne192) longer than the others, whatever the GPU count.
# Per-Startall traces (mpi_trace_<rank>.txt) show whether that is every step
# or one event; ne128 keeps its databases (KEEP_DB) so the slow rank's
# partition can be read. Into trace_r2/. Same staged backend as asi-r2-gpu1.
set -uo pipefail
exec 2>&1
cd "${SLURM_SUBMIT_DIR}"
export CASES_DIR=$PWD/trace_r2
source rorqual/env.sh
export ASI_PRELOAD="$BUILD_SCAL/tools/libmpi_timer_trace.so" MPI_TIMER_TRACE=1
nvidia-smi -L; nvidia-smi topo -m

KEEP_DB=1 try trace_gpu_ne128_np4 128 4 gpu 500
try trace_gpu_ne192_np4 192 4 gpu 500
echo "== done $(date)"
