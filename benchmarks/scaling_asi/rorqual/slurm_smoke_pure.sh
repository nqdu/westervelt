#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=2
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gpus-per-node=h100:1
#SBATCH --time=00:30:00
#SBATCH --account=rrg-liuqy
#SBATCH --job-name=pure-smoke
#SBATCH --output=logs/%x-%j.out
#
# Check of the pure-physics harness before the scaling jobs of ../scaling_el and
# ../scaling_ac: ne=16, 2 ranks, 50 steps, xfwd_el and xfwd_ac, CPU and GPU.
# Exits non-zero if any case fails, so dependent jobs (afterok) do not start.
# Submit from benchmarks/scaling_asi.
set -uo pipefail
exec 2>&1
cd "${SLURM_SUBMIT_DIR}"
fail=0
for ph in el ac; do
    (
        export PHYSICS=$ph CASES_DIR="$(pwd)/cases_smoke"
        source rorqual/env.sh
        ok=0
        run_case smoke_${ph}_cpu 16 2 cpu 50 || ok=1
        run_case smoke_${ph}_gpu 16 2 gpu 50 || ok=1
        grep -h "max norm" "$CASES_DIR"/smoke_${ph}_*/run_fwd.log | sed "s/^/   $ph: /"
        exit $ok
    ) || fail=1
done
echo "== done, fail=$fail"
exit $fail
