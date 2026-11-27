#!/bin/bash
#
# Metal (Apple silicon) build of the solver, MT2 of .claude/plans/gpu-portability.md:
# configure + build, the host tests, then the device suites that run on Metal
# (GpuApiDevice, AcousticForceDevice = the go/no-go numbers, ElasticForceDevice).
#
#   bash benchmarks/build_metal.sh [build_dir [bin_dir]]
#   CPU_ONLY=1 bash benchmarks/build_metal.sh [build_dir [bin_dir]]   # the CPU precondition
#
# metal-cpp is cloned by CMake into external/metal-cpp on the first configure
# (WSEM_METALCPP_TAG); METALCPP=<dir> passes an existing copy as WSEM_METALCPP_DIR.
#
# Prerequisites (once):
#   - macOS 26+ on Apple silicon (M1 or later), Xcode 26 and its command line tools
#   - the Metal toolchain, a separate component since Xcode 26:
#         xcodebuild -downloadComponent MetalToolchain
#     (or Xcode > Settings > Components); check: xcrun -sdk macosx metal --version
#   - Homebrew: brew install cmake open-mpi hdf5-mpi
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
NCPU="$(sysctl -n hw.ncpu 2>/dev/null || echo 8)"
export OMP_NUM_THREADS=1

if [ "${CPU_ONLY:-0}" = 1 ]; then
    BUILD="${1:-$ROOT/build_cpu}"
    BIN="${2:-$BUILD/bin}"
    cmake -S "$ROOT" -B "$BUILD" -DCMAKE_BUILD_TYPE=Release -DWSEM_BUILD_TESTING=ON \
          -DEXECUTABLE_OUTPUT_PATH="$BIN"
    cmake --build "$BUILD" -j "$NCPU"
    cmake --build "$BUILD" --target test-host
    echo "build_metal (CPU only): OK"
    exit 0
fi

BUILD="${1:-$ROOT/build_metal}"
BIN="${2:-$BUILD/bin}"
xcrun -sdk macosx metal --version > /dev/null 2>&1 || {
    echo "no Metal toolchain: run  xcodebuild -downloadComponent MetalToolchain"; exit 1; }

cmake -S "$ROOT" -B "$BUILD" -DCMAKE_BUILD_TYPE=Release \
      -DWSEM_ENABLE_GPU=ON -DWSEM_GPU_BACKEND=METAL ${METALCPP:+-DWSEM_METALCPP_DIR="$METALCPP"} \
      -DWSEM_BUILD_TESTING=ON -DEXECUTABLE_OUTPUT_PATH="$BIN"
cmake --build "$BUILD" -j "$NCPU"
ls -l "$BIN/wsem.metallib"

# host tests first, then the device suites that exist on Metal so far
cmake --build "$BUILD" --target test-host
export WSEM_METALLIB="$BIN/wsem.metallib"
"$BUILD/tests/unit_gpu_api" --gtest_filter='GpuApiDevice.*'
"$BUILD/tests/unit_acoustic_force" --gtest_filter='AcousticForceDevice.*'
"$BUILD/tests/unit_elastic_force" --gtest_filter='ElasticForceDevice.*'
echo "build_metal: OK"
