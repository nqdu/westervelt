#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --gpus-per-node=nvidia_h100_80gb_hbm3_1g.10gb:1   # a GPU node for -march=native; nothing runs on the GPU
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --account=rrg-liuqy
#SBATCH --job-name=wsem-build-hip
#SBATCH --output=%x-%j.out
#
# HIP (AMD) build of the solver: compile + link for gfx90a and gfx942, then the
# host tests. The cluster has only NVIDIA GPUs, so this checks that the HIP
# backend COMPILES; it is never run on a device here.
#
#   sbatch benchmarks/build_hip.sh [build_dir [bin_dir]]
#   bash   benchmarks/build_hip.sh [build_dir [bin_dir]]    # on a compute node
#
# Toolchain: fwi/work stays loaded (gcc 12.3, OpenMPI 4.1.5, HDF5 1.14.2,
# CMake 3.31) and CMake is pointed at the HIP 6.4.1 install on cvmfs directly.
# `module load rocm-compilers/19.0.0 hip/6.4.1` would swap gcccore 12.3 for 14.3
# and deactivate OpenMPI/HDF5, so it is NOT loaded; its paths are set by hand:
#
#   HIP_PATH = ROCM_PATH       the HIP runtime, headers and hip/hip-lang CMake packages
#   rocm-llvm 19.0.0           amdclang (the HIP compiler), the amdgcn device
#                              bitcode, and the comgr / hsa-runtime64 / AMDDeviceLibs
#                              packages hip-config looks for
#   rocthrust 3.3.0, rocprim   thrust::fill in MemoryPool.cpp
#
# rocm-llvm's clang++.cfg pins --gcc-install-dir to gcc 14. The .cu files are
# compiled against gcc 12's libstdc++ instead, the same one the .cpp files see,
# so the HIP flags override it with gcc 12's install dir.
set -euo pipefail

ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
BUILD="${1:-$ROOT/build_hip}"
BIN="${2:-$BUILD/bin}"
ARCH="${WSEM_HIP_ARCH:-gfx90a;gfx942}"

module use $HOME/.modules
module load fwi/work
export OMP_NUM_THREADS=1

CVMFS=/cvmfs/soft.computecanada.ca/easybuild/software/2023/x86-64-v4/Compiler
export HIP_PATH=$CVMFS/rocm19/hip/6.4.1
export ROCM_PATH=$HIP_PATH
ROCM_LLVM=$CVMFS/gcccore/rocm-llvm/19.0.0
export HIP_CLANG_PATH=$ROCM_LLVM/bin
# amdclang links through the system ld.lld wrapper, which execs `lld` from PATH.
# Appended, not prepended: c++/gcc must still resolve to fwi/work's gcc 12.
export PATH="$PATH:$ROCM_LLVM/bin"
export HIP_DEVICE_LIB_PATH=$ROCM_LLVM/amdgcn/bitcode
ROCTHRUST=$CVMFS/rocm19/rocthrust/3.3.0
ROCPRIM=$CVMFS/rocm19/rocprim/3.4.0
GCC12=/cvmfs/soft.computecanada.ca/gentoo/2023/x86-64-v3/usr/lib/gcc/x86_64-pc-linux-gnu/12

# libamdhip64 finds its own dependencies (hsa-runtime64, comgr in rocm-llvm,
# rocprofiler-register) through its RPATH at run time; GNU ld, which links the
# executables, has to be told where they are
ROCPROF_REG=$CVMFS/gcccore/rocprofiler-register/0.4.0
LINK_FLAGS="-Wl,-rpath-link,$ROCM_LLVM/lib -Wl,-rpath-link,$ROCPROF_REG/lib"
# libamdhip64 was built with gcc 14 and needs libstdc++ symbols gcc 12's lacks
# (GLIBCXX_3.4.32). Link against gcc 14's libstdc++, the one every binary here
# already loads at run time (the prefix's default); the code itself is still
# compiled against gcc 12's headers throughout.
GCC14=/cvmfs/soft.computecanada.ca/gentoo/2023/x86-64-v3/usr/lib/gcc/x86_64-pc-linux-gnu/14
LINK_FLAGS="$LINK_FLAGS -L$GCC14"

HIP_FLAGS="--rocm-path=$ROCM_PATH --hip-path=$HIP_PATH"
HIP_FLAGS="$HIP_FLAGS --rocm-device-lib-path=$HIP_DEVICE_LIB_PATH --gcc-install-dir=$GCC12"

echo "host $(hostname); HIP $HIP_PATH; archs $ARCH"
mkdir -p "$BUILD"
cd "$BUILD"
cmake "$ROOT" \
    -DCMAKE_BUILD_TYPE=Release \
    -DWSEM_ENABLE_GPU=ON \
    -DWSEM_GPU_BACKEND=HIP \
    -DWSEM_HIP_ARCH="$ARCH" \
    -DWSEM_BUILD_TESTING=ON \
    -DEXECUTABLE_OUTPUT_PATH="$BIN" \
    -DCMAKE_HIP_COMPILER="$ROCM_LLVM/bin/clang++" \
    -DCMAKE_HIP_COMPILER_ROCM_ROOT="$ROCM_PATH" \
    -DCMAKE_HIP_FLAGS="$HIP_FLAGS" \
    -DCMAKE_EXE_LINKER_FLAGS="$LINK_FLAGS" \
    -DCMAKE_PREFIX_PATH="$HIP_PATH;$ROCM_LLVM;$ROCTHRUST;$ROCPRIM"

make -j "${SLURM_CPUS_PER_TASK:-16}"

# the host tests only: there is no AMD device to run the device suites on
make test-host
echo "build_hip: OK"
