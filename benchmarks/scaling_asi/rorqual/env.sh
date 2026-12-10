#!/bin/bash
# Environment of the Rorqual scaling jobs: sourced by rorqual/slurm_*.sh after
# `cd $SLURM_SUBMIT_DIR` (benchmarks/scaling_asi, or scaling_el / scaling_ac,
# whose env.sh set PHYSICS and source this one; submit from that directory).
#
#   build_scal/{cpu,gpu,gpuaware}/bin   built by rorqual/slurm_build.sh on a GPU
#                                       node (-march=native must match the runs)
#   build_scal/tools/libmpi_timer.so    PMPI time split, preloaded into every xasi
#   build_scal/tools/libftz.so          FTZ/DAZ, diagnostic runs only
#   cases_r2/ (in the submit directory) this round's cases (cases/ = Nov 2026)
module use $HOME/.modules
module load fwi/work cuda
# RQ_COMPILER=intel: binaries from an icpx tree need the Intel builds of Open MPI
# and HDF5 at run time (Lmod swaps them in with the compiler)
[ "${RQ_COMPILER:-gcc}" = intel ] && module load intel/2023.2.1
export PATH=$CUDA_HOME/bin:$PATH OMP_NUM_THREADS=1 UCX_VFS_ENABLE=n

RQ_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RQ_ROOT="$(cd "$RQ_DIR/../../.." && pwd)"
BUILD_SCAL="${BUILD_SCAL:-$RQ_ROOT/build_scal}"   # build_rq: the Dec 9 weights
export CPU_BIN="$BUILD_SCAL/${CPU_TREE:-cpu}/bin"   # CPU_TREE=cpu_precise: see slurm_build.sh
export GPU_BIN="$BUILD_SCAL/gpu/bin"
export GPUAWARE_BIN="$BUILD_SCAL/gpuaware/bin"
export MPI_TIMER_LIB="$BUILD_SCAL/tools/libmpi_timer.so"
export FTZ_LIB="$BUILD_SCAL/tools/libftz.so"
export CASES_DIR="${CASES_DIR:-$(pwd)/cases_r2}"
export ASI_PRELOAD="${ASI_PRELOAD-$MPI_TIMER_LIB}"
mkdir -p "$CASES_DIR"

# CUDA-aware runs: UCX with CUDA memory support (README: ucx-cuda + pml ucx)
use_gpuaware_env() {
    module load ucx-cuda/1.14.1
    export OMPI_MCA_pml=ucx
}

source "$RQ_DIR/../lib.sh"
try() { run_case "$@" || echo "   CASE FAILED: $*"; }
echo "physics $PHYSICS  host $(hostname)  job ${SLURM_JOB_ID:-}  $(date)  commit $(git -C "$RQ_ROOT" rev-parse --short HEAD)"
