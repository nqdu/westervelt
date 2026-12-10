#!/bin/bash
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=4
#SBATCH --mem=240G
#SBATCH --gpus-per-node=h100:4
#SBATCH --time=01:30:00
#SBATCH --account=rrg-liuqy
#SBATCH --job-name=ac-r2-gpu4
#SBATCH --output=logs/%x-%j.out
#
# Pure acoustic (xfwd_ac), 8 GPUs on 2 nodes and 16 on 4, host-staged halo.
# Not part of the first round: submit only if the 1-node runs call for it.
set -uo pipefail
exec 2>&1
cd "${SLURM_SUBMIT_DIR}"; source rorqual/env.sh
BACKEND=${BACKEND:-gpu}
[ "$BACKEND" = gpuaware ] && use_gpuaware_env
echo "backend $BACKEND"
for ne in 128 192; do
    echo "== strong scaling, ne=$ne"
    for np in 16 8; do try strong_${BACKEND}_ne${ne}_np$np $ne $np $BACKEND 500; done
done
echo "== weak scaling, ~500k elements per GPU"
for pair in 8:192 16:242; do
    np=${pair%%:*}; ne=${pair##*:}; try weak_${BACKEND}_ne${ne}_np$np $ne $np $BACKEND 500
done
echo "== done $(date)"
