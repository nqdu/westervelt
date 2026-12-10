#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=64
#SBATCH --cpus-per-task=1
#SBATCH --mem=128G
#SBATCH --gpus-per-node=nvidia_h100_80gb_hbm3_1g.10gb:1
#SBATCH --time=02:30:00
#SBATCH --account=rrg-liuqy
#SBATCH --job-name=asi-r2-cpuL
#SBATCH --output=logs/%x-%j.out
#
# CPU, one node: strong scaling on the 1.18M-element mesh, 8..64 ranks.
set -uo pipefail
exec 2>&1
cd "${SLURM_SUBMIT_DIR}"; source rorqual/env.sh

echo "== strong scaling, ne=128 (1.18M elements), 8..64 ranks"
for np in 64 32 16 8; do try strong_cpu_ne128_np$np 128 $np cpu 500; done
echo "== done $(date)"
