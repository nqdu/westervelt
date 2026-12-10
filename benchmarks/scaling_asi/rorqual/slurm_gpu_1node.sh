#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=4
#SBATCH --mem=240G
#SBATCH --gpus-per-node=h100:4
#SBATCH --time=01:45:00
#SBATCH --account=rrg-liuqy
#SBATCH --job-name=asi-r2-gpu1
#SBATCH --output=logs/%x-%j.out
#
# GPU, one node, 1..4 H100 with one rank each. BACKEND=gpu (host-staged halo,
# default) or gpuaware (CUDA-aware MPI over UCX):
#   sbatch --export=ALL,BACKEND=gpuaware -J asi-r2-aware1 rorqual/slurm_gpu_1node.sh
set -uo pipefail
exec 2>&1
cd "${SLURM_SUBMIT_DIR}"; source rorqual/env.sh
BACKEND=${BACKEND:-gpu}
[ "$BACKEND" = gpuaware ] && use_gpuaware_env
echo "backend $BACKEND"; nvidia-smi -L

for ne in 128 192; do
    echo "== strong scaling, ne=$ne"
    for np in 4 2 1; do try strong_${BACKEND}_ne${ne}_np$np $ne $np $BACKEND 500; done
done
try rep_${BACKEND}_ne128_np4 128 4 $BACKEND 500
echo "== weak scaling, ~500k elements per GPU"
for pair in 1:96 2:121 4:153; do
    np=${pair%%:*}; ne=${pair##*:}; try weak_${BACKEND}_ne${ne}_np$np $ne $np $BACKEND 500
done
echo "== done $(date)"
