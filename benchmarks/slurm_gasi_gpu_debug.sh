#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-node=4
#SBATCH --time=00:25:00
#SBATCH --account=def-liuqy
#SBATCH --partition=debug
#SBATCH --job-name=wsem-gasi-dbg
#SBATCH --output=%x-%j.out
#
# Catch the thrust cudaErrorInvalidDevice at NP=2 with a real backtrace.
# xfwd_grav0 runs fine on GPU at NP=2 and NP=4 and it calls detail::fill on
# device memory too, so "thrust is broken at NP>1" is not the whole story --
# this pins down which call and on which device.
set -e
module use $HOME/.modules
module load fwi/work cuda
export PATH=$CUDA_HOME/bin:$PATH
export OMP_NUM_THREADS=1
export CUDA_LAUNCH_BLOCKING=1
exec 2>&1

ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
GPU_BIN="$ROOT/build_gpu/bin"
CASE="$ROOT/benchmarks/regression_gasi"

echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset>}"
nvidia-smi --query-gpu=index,name --format=csv,noheader || true

cd "$CASE"
echo "=== rebuild the gravity-OFF case at NP=2 (the failing one) ==="
mpirun -np 2 "$GPU_BIN/xmesh3D"       > /dev/null
mpirun -np 2 "$GPU_BIN/xgen_database" > /dev/null

echo
echo "=== NP=1 under gdb (known good, for contrast) ==="
mpirun -np 1 gdb -batch -ex run -ex bt --args "$GPU_BIN/xgasi" --gpu_mode 2>&1 \
  | grep -E "^#[0-9]|exited|thrust|invalid device|Program received" | head -20

echo
echo "=== NP=2 under gdb, catching the throw ==="
mpirun -np 2 gdb -batch -ex "catch throw" -ex run -ex bt -ex "print \$_siginfo" \
  --args "$GPU_BIN/xgasi" --gpu_mode 2>&1 \
  | grep -E "^#[0-9]|Catchpoint|thrust|invalid device|exited|Program received" | head -40
