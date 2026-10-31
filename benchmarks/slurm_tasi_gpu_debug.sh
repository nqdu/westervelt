#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-node=1
#SBATCH --time=00:20:00
#SBATCH --account=def-liuqy
#SBATCH --partition=debug
#SBATCH --job-name=wsem-tasi-dbg
#SBATCH --output=%x-%j.out
#
# Localise the invalid device access that xtasi --gpu_mode hits during
# TASISolver::initialize(). The symptom is a std::bad_alloc out of
# DeviceAllocator::allocate at init.cpp:269 plus an Xid 31 MMU fault, which is
# the signature of a STICKY error from an earlier bad kernel surfacing at the
# next cudaMalloc -- so the allocation is the victim, not the culprit.
#
# compute-sanitizer names the real kernel and the faulting address.
set -uo pipefail
module use $HOME/.modules
module load fwi/work cuda
export PATH=$CUDA_HOME/bin:$PATH
export OMP_NUM_THREADS=1
exec 2>&1

ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
GPU_BIN="$ROOT/build_gpu/bin"

# a scratch copy at NP=1, so the NP=4 state of the real example survives
W="$ROOT/EXAMPLES/.tasi_dbg"
rm -rf "$W"; mkdir -p "$W/OUTPUT_FILES"
cp -r "$ROOT/EXAMPLES/thermoelastic/DATA" "$W/"
cd "$W"

echo "########## mesh + database at NP=1 ##########"
mpirun -np 1 "$GPU_BIN/xmesh3D"       > mesh.log 2>&1 || tail -5 mesh.log
mpirun -np 1 "$GPU_BIN/xgen_database" > db.log   2>&1 || tail -5 db.log
echo "ok"

echo
echo "########## 1. CUDA_LAUNCH_BLOCKING=1 ##########"
# makes the abort happen AT the offending launch rather than at the next call
CUDA_LAUNCH_BLOCKING=1 "$GPU_BIN/xtasi" --gpu_mode 2>&1 | tail -25

echo
echo "########## 2. compute-sanitizer memcheck ##########"
# Capture everything, then filter. Filtering inline drowned the real finding in
# UCX's CUDA probing (it calls cuCtxGetDevice before any context exists, which
# compute-sanitizer reports at length and which is harmless). ob1 avoids that.
export OMPI_MCA_pml=ob1
compute-sanitizer --tool memcheck --print-limit 5 --error-exitcode 0 \
    "$GPU_BIN/xtasi" --gpu_mode > sanitizer.log 2>&1 || true

echo "--- first invalid access, with its kernel and backtrace ---"
grep -nE "Invalid __|Program hit cuda|out of bounds|ERROR SUMMARY" sanitizer.log | head -10
echo
# the block around the first Invalid: the kernel name is on the "at ..." line
awk '/Invalid __/{f=1} f{print; n++} n>40{exit}' sanitizer.log \
  | grep -vE "libucp|libuct|libucs|openmpi|libmpi|libcuda" | head -40

echo
echo "DONE"
