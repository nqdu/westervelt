#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-node=4
#SBATCH --time=00:40:00   # 4 GPUs x 40 min = 160 GPU-min, under the 180 cap
#SBATCH --account=def-liuqy
#SBATCH --partition=debug
#SBATCH --job-name=wsem-gasi-validate
#SBATCH --output=%x-%j.out
#
# Validation for the GASI equation completion: the explicit Coriolis pair
# (Eqs. 170/171), the auxiliary interface trace (Eq. 106), and the non-symmetric
# GammaF/Gamma^{p,S} contraction fix.
#
# Two parts:
#   1. the full CPU regression, which the login node is too contended to run
#      (it kills a 60-step job partway through);
#   2. CPU vs GPU on the rotation case at NP=1. That case has gravity AND
#      rotation on, so it is the only one that drives every kernel touched
#      here: both new CUDA kernels (aux Coriolis, ac2ac interface trace) and
#      all four fixed Gamma contractions. NP=1 because xgasi on GPU at NP>=2
#      fails in the mechanical Newmark predictor, which is separate, pre-existing
#      and unrelated to gravity (it reproduces with gravity off).
set -e
module use $HOME/.modules
module load fwi/work cuda
export PATH=$CUDA_HOME/bin:$PATH
export OMP_NUM_THREADS=1
exec 2>&1

ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
CPU_BIN="$ROOT/bin"
GPU_BIN="$ROOT/build_gpu/bin"

echo "===================== 1. CPU regression ====================="
cd "$ROOT"
NP=2 BIN="$CPU_BIN" bash benchmarks/regression_gasi/run.sh

echo
echo "============== 2. rotation case: CPU vs GPU at NP=1 =============="
# run.sh left out_rot1 = CPU, NP=1, gravity+rotation on. Re-run exactly that
# case with the GPU binaries and compare; the mesh/database are rebuilt at NP=1
# because run.sh's last case partitioned them for NP=2.
cd "$ROOT/benchmarks/regression_gasi"
source ./lib.sh
BIN="$GPU_BIN"
GPUFLAG="--gpu_mode"
run_case gpu_rot1 1 true 6.67430e-11 "0.0, 0.0, 7.292e-5"

# Tolerance: check C documents ~5e-3 of rank-to-rank spread in a float build,
# driven by the reference field, not by the coupled loop. CPU vs GPU reorders
# the same sums the same way a repartition does, so it is bounded by the same
# effect; 2e-2 is check C's bound and is what a real kernel discrepancy would
# have to beat.
python3 check_gasi.py out_rot1 out_gpu_rot1 "rotation: CPU vs GPU at NP=1" 2e-2

echo
echo "===================== per-case logs ====================="
for f in run_*_gasi.log; do
    [ -f "$f" ] || continue
    echo "--- $f (last 12 lines) ---"
    tail -12 "$f"
done
