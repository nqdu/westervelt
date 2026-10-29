#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=96
#SBATCH --cpus-per-task=1
#SBATCH --gpus-per-node=4
#SBATCH --time=00:40:00   # 4 GPUs x 40 min = 160 GPU-min, under the 180 cap
#SBATCH --account=def-liuqy
#SBATCH --partition=debug
#SBATCH --job-name=asi-scal-pilot
#SBATCH --output=logs/%x-%j.out
#
# Sizing run, not part of the figures: does the mesher handle the largest GPU
# meshes, how long do the extreme cases take per step, and do they fit?
set -uo pipefail
module use $HOME/.modules
module load fwi/work cuda
export PATH=$CUDA_HOME/bin:$PATH OMP_NUM_THREADS=1 UCX_VFS_ENABLE=n
exec 2>&1
cd "${SLURM_SUBMIT_DIR}"; source ./lib.sh
try() { run_case "$@" || echo "   CASE FAILED: $*"; }
try pilot_cpu_ne26_np1    26  1 cpu 30     # weak CPU base, ~10k elements
try pilot_cpu_ne56_np96   56 96 cpu 30     # strong CPU mesh, ~100k
try pilot_gpu_ne112_np1  112  1 gpu 30     # shared mesh, ~800k
try pilot_gpu_ne160_np1  160  1 gpu 30     # big strong GPU mesh, ~2.3M
try pilot_gpu_ne192_np4  192  4 gpu 30     # weak GPU top on 4 of its 16 GPUs, ~4M
for d in cases/pilot_*; do echo "$d: $(cat $d/stages.txt 2>/dev/null | tr '\n' ' ') $(grep -m1 'average running' $d/run_asi.log 2>/dev/null)"; done
echo "== done"
