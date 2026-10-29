#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=96
#SBATCH --cpus-per-task=1
#SBATCH --gpus-per-node=4
#SBATCH --time=00:40:00   # 4 GPUs x 40 min = 160 GPU-min, under the 180 cap
#SBATCH --account=def-liuqy
#SBATCH --partition=debug
#SBATCH --job-name=gasi-scal-pilot
#SBATCH --output=logs/%x-%j.out
#
# Pilot for the GASI scaling study: a few short runs that size the real ladders
# (which mesh a single CPU rank can still finish, how much a GPU holds, how
# long the python mesher takes). Its timings are not used in the figures.
set -uo pipefail
module use $HOME/.modules
module load fwi/work cuda
export PATH=$CUDA_HOME/bin:$PATH
export OMP_NUM_THREADS=1
exec 2>&1

cd "${SLURM_SUBMIT_DIR}"
source ./lib.sh

# peak device memory, sampled while the GPU cases run
nvidia-smi --query-gpu=timestamp,index,memory.used --format=csv,noheader -l 5 \
    > logs/pilot_gpu_mem.csv &
SMI=$!

try() { run_case "$@" || echo "   PILOT CASE FAILED: $*"; }

# ordered so that the cases whose cost is least known come last
try pilot_gpu_ne12_np1  12 1  gpu 15
try pilot_cpu_ne12_np96 12 96 cpu 15
try pilot_gpu_ne24_np1  24 1  gpu 15
try pilot_gpu_ne24_np4  24 4  gpu 15
try pilot_cpu_ne24_np96 24 96 cpu 15
try pilot_cpu_ne12_np1  12 1  cpu 10
make_mesh 38 || echo "   PILOT: mesh ne=38 FAILED"

kill $SMI
echo "peak GPU memory (MiB) per device:"
sort -t, -k2,2 -k3,3n logs/pilot_gpu_mem.csv | awk -F, '{m[$2]=$3} END {for (i in m) print i, m[i]}'
