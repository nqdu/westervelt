#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-node=4
#SBATCH --time=00:30:00   # 4 GPUs x 30 min = 120 GPU-min, under the 180 cap
#SBATCH --account=def-liuqy
#SBATCH --partition=debug
#SBATCH --job-name=wsem-gasi-gpu
#SBATCH --output=%x-%j.out
#
# GASI on GPU. Split out from slurm_gravity_gpu.sh because the reference stage
# is already validated there and re-running it just delays this answer.
set -e
module use $HOME/.modules
module load fwi/work cuda
export PATH=$CUDA_HOME/bin:$PATH
export OMP_NUM_THREADS=1
exec 2>&1

ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
GPU_BIN="$ROOT/build_gpu/bin"

echo "===================== GASI regression on GPU ====================="
cd "$ROOT"
NP=2 BIN="$GPU_BIN" GPU=1 bash benchmarks/regression_gasi/run.sh || true

echo
echo "===================== per-case logs ====================="
cd "$ROOT/benchmarks/regression_gasi"
for f in run_*_gasi.log; do
    [ -f "$f" ] || continue
    echo "--- $f (last 25 lines) ---"
    tail -25 "$f"
done
