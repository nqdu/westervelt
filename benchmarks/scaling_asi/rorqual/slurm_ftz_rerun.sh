#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=64
#SBATCH --cpus-per-task=1
#SBATCH --mem=128G
#SBATCH --gpus-per-node=nvidia_h100_80gb_hbm3_1g.10gb:1
#SBATCH --time=02:00:00
#SBATCH --account=rrg-liuqy
#SBATCH --job-name=ftz-r2-rerun
#SBATCH --output=logs/%x-%j.out
#
# Redo the FTZ/DAZ (diagnostic) strong and weak CPU series of ASI, elastic and
# acoustic, one after the other, each into its own <study>/profile_r2. The first
# el-r2-cpu/ac-r2-cpu jobs wrote theirs into scaling_asi/profile_r2 at the same
# time (a $(pwd) after run_case), over the ASI series and over each other.
# Submit from benchmarks/scaling_asi.
set -uo pipefail
exec 2>&1
BENCH=$(cd "${SLURM_SUBMIT_DIR}/.." && pwd)

for study in scaling_asi scaling_el scaling_ac; do
  (
    cd "$BENCH/$study"
    export CASES_DIR="$BENCH/$study/profile_r2"
    source rorqual/env.sh
    export ASI_PRELOAD="$MPI_TIMER_LIB:$FTZ_LIB"
    echo "#### $study ($PHYSICS), FTZ/DAZ -> $CASES_DIR"
    echo "== strong scaling, ne=64 (147k elements)"
    for np in 64 32 16 8 4 2 1; do try strong_cpu_ne64_np$np 64 $np cpu 500; done
    echo "== weak scaling, ~20k elements per rank"
    for pair in 1:33 2:42 4:52 8:66 16:83 32:105 64:132; do
        np=${pair%%:*}; ne=${pair##*:}; try weak_cpu_ne${ne}_np$np $ne $np cpu 500
    done
  )
done
echo "== done $(date)"
