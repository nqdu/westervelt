#!/bin/bash
#SBATCH --account=rrg-liuqy
#SBATCH --gpus-per-node=nvidia_h100_80gb_hbm3_1g.10gb:1
#SBATCH --cpus-per-task=1
#SBATCH --output=logs/%x-%j.out
#
# CPU scaling campaign with the Dec 9 METIS weights (build_rq), one rank count
# per job, the job sized to it (NP cores, 1..64: one GPU node; a job may hold
# only one MIG slice, so CPU runs cannot span nodes on rrg-liuqy). For each study
# in STUDIES (default asi el ac), into benchmarks/scaling_<p>/rorqual-cpu/:
#   strong, 147k elements (ne64)        every NP
#   weak, ~20k elements per rank        every NP
#   strong, 1.18M elements (ne128)      NP = 16, 32, 64
#   repeat of ne64 at 64 ranks          NP = 64
# As built (no FTZ), MPI timer preloaded. Intel build (icpx -O3, FTZ/DAZ on):
#   --export=ALL,NP=..,RQ_COMPILER=intel,BUILD_SCAL=<root>/build_rq_intel,OUT_NAME=rorqual-cpu-intel
# GCC build with FTZ/DAZ preloaded (diagnostic):  --export=ALL,NP=..,FTZ=1,OUT_NAME=rorqual-cpu-ftz
# NP=4..32 share a node: --ntasks-per-socket=NP/2 keeps the two sockets even,
# otherwise Open MPI's default by-socket mapping can refuse to bind.
# Submit from benchmarks/scaling_asi:
#   sbatch -N1 -n NP --mem=.. -t .. -J rq-cpu-npNP --export=ALL,NP=NP rorqual/campaign_cpu.sh
set -uo pipefail
exec 2>&1
: "${NP:?set NP}"
echo "allocated $(grep Cpus_allowed_list /proc/self/status)"
BENCH=$(cd "$SLURM_SUBMIT_DIR/.." && pwd)
export BUILD_SCAL="${BUILD_SCAL:-$(cd "$BENCH/.." && pwd)/build_rq}"
weak_ne() { case $1 in 1) echo 33;; 2) echo 42;; 4) echo 52;; 8) echo 66;; 16) echo 83;;
                       32) echo 105;; 64) echo 132;; 128) echo 166;; *) return 1;; esac; }

for p in ${STUDIES:-asi el ac}; do
  (
    cd "$BENCH/scaling_$p"
    OUT=$PWD/${OUT_NAME:-rorqual-cpu}; mkdir -p "$OUT"
    export PHYSICS=$p CASES_DIR=$OUT/cases
    source rorqual/env.sh
    # FTZ=1: flush-to-zero/denormals-are-zero preloaded into the solver stage only
    [ -n "${FTZ:-}" ] && export ASI_PRELOAD="$MPI_TIMER_LIB:$FTZ_LIB"
    log() { "$@" 2>&1 | tee -a "$OUT/runs.log"; }
    echo "#### $p, $NP ranks, job $SLURM_JOB_ID on $SLURM_JOB_NODELIST" | tee -a "$OUT/runs.log"
    log try strong_cpu_ne64_np$NP 64 $NP cpu 500
    ne=$(weak_ne $NP) && log try weak_cpu_ne${ne}_np$NP $ne $NP cpu 500
    case $NP in 16|32|64|128) log try strong_cpu_ne128_np$NP 128 $NP cpu 500 ;; esac
    [ "$NP" = 64 ] && log try rep_cpu_ne64_np64 64 64 cpu 500
  )
done
echo "== done $(date)"
