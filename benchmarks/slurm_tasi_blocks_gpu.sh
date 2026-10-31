#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-node=1
#SBATCH --time=00:15:00
#SBATCH --account=def-liuqy
#SBATCH --partition=debug
#SBATCH --job-name=wsem-tasi-blk
#SBATCH --output=%x-%j.out
#
# Reproduce, in a one-element harness, the device defect that stops xtasi
# --gpu_mode: the TASI diagonal blocks are what BlockJacobiPrec applies CG to,
# and integration_tasi_blocks has always run them with GPU_MODE false, so the
# CUDA path in them was never executed. TASIBlocksGpu.* runs it.
#
# No guard involved, no full solver: just the block, on one element, CPU vs GPU,
# then the same under compute-sanitizer for the kernel and the address.
set -uo pipefail
module use $HOME/.modules
module load fwi/work cuda
export PATH=$CUDA_HOME/bin:$PATH
export OMP_NUM_THREADS=1
# UCX probes CUDA (cuCtxGetDevice) before any context exists, from BOTH the pml
# and the osc components. compute-sanitizer reports each probe as an error, and
# they eat the --print-limit budget before any real finding is shown -- which is
# exactly how a 378-error run printed nothing useful. Disable both.
export OMPI_MCA_pml=ob1
export OMPI_MCA_osc=^ucx
exec 2>&1

ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
cd "$ROOT"

run_case () {
    local bin="$1" filter="$2" tag="$3"
    echo "########## $tag : plain run ##########"
    CUDA_LAUNCH_BLOCKING=1 "$bin" --gtest_filter="$filter" 2>&1 | tail -22
    echo "exit: ${PIPESTATUS[0]}"
    echo
    echo "########## $tag : compute-sanitizer ##########"
    compute-sanitizer --tool memcheck --print-limit 20 --error-exitcode 0 \
        "$bin" --gtest_filter="$filter" > "sanitizer_$tag.log" 2>&1 || true
    grep -nE "Invalid __|out of bounds|ERROR SUMMARY" "sanitizer_$tag.log" | head -8
    echo "--- first finding (UCX frames filtered) ---"
    awk '/Invalid __/{f=1} f{print; n++} n>26{exit}' "sanitizer_$tag.log" \
      | grep -vE "libucp|libuct|libucs|openmpi|libmpi|libcuda|libc\.so" | head -26
    echo
}

run_case "$ROOT/build_gpu/tests/integration_tasi_blocks"   'TASIBlocksGpu.*'   blocks
run_case "$ROOT/build_gpu/tests/integration_tasi_operator" 'TASIOperatorGpu.*' operator

echo
echo "DONE"
