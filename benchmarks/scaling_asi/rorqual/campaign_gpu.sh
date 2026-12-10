#!/bin/bash
#SBATCH --account=rrg-liuqy
#SBATCH --cpus-per-task=4
#SBATCH --output=logs/%x-%j.out
#
# GPU scaling campaign with the Dec 9 METIS weights (build_rq), one GPU count
# per job (NP GPUs, 4 per node, one rank per GPU). Every case runs staged
# ("gpu") and CUDA-aware ("gpuaware"); the aware run reuses the staged run's
# mesh and database (REUSE_DB), which are then deleted. For each study in
# STUDIES (default asi el ac), into benchmarks/scaling_<p>/rorqual-gpu/:
#   strong, 1.18M (ne128) and 3.98M (ne192) elements
#   weak, ~500k elements per GPU
#   repeat of ne128 on 4 GPUs           NP = 4
# Submit from benchmarks/scaling_asi:
#   sbatch -N nodes --ntasks-per-node=g --gpus-per-node=h100:g --mem=.. -t .. \
#          -J rq-gpu-npNP --export=ALL,NP=NP[,STUDIES=asi] rorqual/campaign_gpu.sh
set -uo pipefail
exec 2>&1
: "${NP:?set NP}"
BENCH=$(cd "$SLURM_SUBMIT_DIR/.." && pwd)
export BUILD_SCAL=$(cd "$BENCH/.." && pwd)/build_rq
weak_ne() { case $1 in 1) echo 96;; 2) echo 121;; 4) echo 153;; 8) echo 192;; 16) echo 242;; *) return 1;; esac; }
nvidia-smi -L
lsmod 2>/dev/null | grep -E "nvidia_peermem|gdrdrv" || echo "no nvidia_peermem/gdrdrv on $(hostname)"

for p in ${STUDIES:-asi el ac}; do
  (
    cd "$BENCH/scaling_$p"
    OUT=$PWD/rorqual-gpu; mkdir -p "$OUT"
    export PHYSICS=$p CASES_DIR=$OUT/cases
    source rorqual/env.sh
    log() { "$@" 2>&1 | tee -a "$OUT/runs.log"; }
    pair() {   # $1 = study, $2 = NE: staged, then CUDA-aware on the same database
        local g=$1_gpu_ne$2_np$NP a=$1_gpuaware_ne$2_np$NP
        KEEP_DB=1 log try "$g" "$2" "$NP" gpu 500
        if grep -qs "time elapsed" "$CASES_DIR/$g/run_$STAGE.log" && [ -d "$CASES_DIR/$g/OUTPUT_FILES" ]; then
            ( use_gpuaware_env; REUSE_DB=$CASES_DIR/$g log try "$a" "$2" "$NP" gpuaware 500 )
        else
            ( use_gpuaware_env; log try "$a" "$2" "$NP" gpuaware 500 )
        fi
        rm -rf "$CASES_DIR/$g/OUTPUT_FILES"
    }
    echo "#### $p, $NP GPUs, job $SLURM_JOB_ID on $SLURM_JOB_NODELIST" | tee -a "$OUT/runs.log"
    pair strong 128
    pair strong 192
    pair weak "$(weak_ne $NP)"
    [ "$NP" = 4 ] && pair rep 128
  )
done
echo "== done $(date)"
