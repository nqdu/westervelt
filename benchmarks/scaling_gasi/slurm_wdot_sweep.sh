#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-node=4
#SBATCH --time=00:05:00
#SBATCH --account=def-liuqy
#SBATCH --partition=debug
#SBATCH --job-name=gasi-wdot-sweep
#SBATCH --output=logs/%x-%j.out
#
# Times the CG solver's dot-product kernel in isolation; see
# wdot_bench/wdot_bench.cu. Built on the login node with
#   nvcc -O3 -arch=sm_90 wdot_bench.cu -o wdot_bench
set -euo pipefail
module use $HOME/.modules
module load fwi/work cuda
cd "${SLURM_SUBMIT_DIR}/wdot_bench"
for n in 338115 2606329 8600000 40000000; do ./wdot_sweep $n; ./wdot_bench $n | grep -A3 "^float" | grep two-stage; done
