#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=64
#SBATCH --cpus-per-task=1
#SBATCH --mem=128G
#SBATCH --gpus-per-node=nvidia_h100_80gb_hbm3_1g.10gb:1
#SBATCH --time=02:30:00
#SBATCH --account=rrg-liuqy
#SBATCH --job-name=ac-r2-cpu
#SBATCH --output=logs/%x-%j.out
#
# Pure acoustic (xfwd_ac), CPU, one node, one core per rank. Same box, element
# counts and rank counts as ../../scaling_asi/rorqual: strong on 147k elements
# (1..64 ranks) and weak at ~20k elements per rank. MPI timer preloaded in
# every run. Then the same two series with FTZ/DAZ preloaded (diagnostic of the
# denormal cost, profile_r2/). Submit from benchmarks/scaling_ac.
set -uo pipefail
exec 2>&1
cd "${SLURM_SUBMIT_DIR}"; source rorqual/env.sh

series() {
    echo "== strong scaling, ne=64 (147k elements)"
    for np in 64 32 16 8 4 2 1; do try strong_cpu_ne64_np$np 64 $np cpu 500; done
    echo "== weak scaling, ~20k elements per rank"
    for pair in 1:33 2:42 4:52 8:66 16:83 32:105 64:132; do
        np=${pair%%:*}; ne=${pair##*:}; try weak_cpu_ne${ne}_np$np $ne $np cpu 500
    done
}
echo "#### as built -> $CASES_DIR"
series
try rep_cpu_ne64_np64 64 64 cpu 500

# run_case leaves us in scaling_asi: anchor on the submit directory
CASES_DIR="$SLURM_SUBMIT_DIR/profile_r2"; mkdir -p "$CASES_DIR"
ASI_PRELOAD="$MPI_TIMER_LIB:$FTZ_LIB"
echo "#### FTZ/DAZ (diagnostic) -> $CASES_DIR"
series
echo "== done $(date)"
