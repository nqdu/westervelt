#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=64
#SBATCH --cpus-per-task=1
#SBATCH --mem=128G
#SBATCH --gpus-per-node=nvidia_h100_80gb_hbm3_1g.10gb:1
#SBATCH --time=02:30:00
#SBATCH --account=rrg-liuqy
#SBATCH --job-name=asi-r2-cpu
#SBATCH --output=logs/%x-%j.out
#
# CPU, one node (64 cores), one core per rank, as built (no FTZ): strong
# scaling on 147k elements and weak scaling at ~20k elements per rank. The
# 1.18M-element strong points are in slurm_cpu_large.sh. Every xasi run has
# the MPI timer preloaded (mpi_prof.txt per case). Submit from scaling_asi/.
set -uo pipefail
exec 2>&1
cd "${SLURM_SUBMIT_DIR}"; source rorqual/env.sh

echo "== strong scaling, ne=64 (147k elements)"
for np in 64 32 16 8 4 2 1; do try strong_cpu_ne64_np$np 64 $np cpu 500; done
try rep_cpu_ne64_np64 64 64 cpu 500
echo "== weak scaling, ~20k elements per rank"
for pair in 1:33 2:42 4:52 8:66 16:83 32:105 64:132; do
    np=${pair%%:*}; ne=${pair##*:}; try weak_cpu_ne${ne}_np$np $ne $np cpu 500
done
echo "== done $(date)"
