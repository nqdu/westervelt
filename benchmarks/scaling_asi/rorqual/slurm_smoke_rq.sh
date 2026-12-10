#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=2
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gpus-per-node=h100:2
#SBATCH --time=00:30:00
#SBATCH --account=rrg-liuqy
#SBATCH --job-name=rq-smoke
#SBATCH --output=logs/%x-%j.out
#
# Gate of the build_rq campaign: every physics on CPU, staged GPU and CUDA-aware
# (the last on the staged run's database, REUSE_DB), 2 ranks, ne16, 50 steps.
# Exits non-zero on any failure, so the campaign jobs (afterok) do not start.
set -uo pipefail
exec 2>&1
BENCH=$(cd "$SLURM_SUBMIT_DIR/.." && pwd)
export BUILD_SCAL=$(cd "$BENCH/.." && pwd)/build_rq
for p in asi el ac; do
  (
    cd "$BENCH/scaling_$p"
    export PHYSICS=$p CASES_DIR=$BENCH/scaling_asi/cases_smoke_rq
    source rorqual/env.sh
    try smoke_${p}_cpu 16 2 cpu 50
    KEEP_DB=1 try smoke_${p}_gpu 16 2 gpu 50
    ( use_gpuaware_env; REUSE_DB=$CASES_DIR/smoke_${p}_gpu try smoke_${p}_gpuaware 16 2 gpuaware 50 )
    for b in cpu gpu gpuaware; do
        echo "   $p $b: $(grep -h 'max norm' $CASES_DIR/smoke_${p}_$b/run_$STAGE.log | tail -2 | tr '\n' ' ')"
    done
    grep -h reused_db $CASES_DIR/smoke_${p}_gpuaware/case.txt
  )
done | tee "$BENCH/scaling_asi/logs/rq-smoke-$SLURM_JOB_ID.summary"
! grep -q "FAILED" "$BENCH/scaling_asi/logs/rq-smoke-$SLURM_JOB_ID.summary"
