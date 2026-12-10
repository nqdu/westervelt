#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --gpus-per-node=nvidia_h100_80gb_hbm3_1g.10gb:1
#SBATCH --time=01:00:00
#SBATCH --account=rrg-liuqy
#SBATCH --job-name=asi-build
#SBATCH --output=logs/%x-%j.out
#
# Build the three xasi trees of the scaling study (CPU, GPU staged, GPU
# CUDA-aware) and the two profiling preloads, on a GPU node so -march=native
# matches the run nodes. Release, single precision, linear elements, no tests.
# TARGETS (default: the mesher, database and xasi) adds executables to the
# existing trees, e.g. for ../scaling_el and ../scaling_ac:
#   sbatch --export=ALL,TARGETS="xfwd_el xfwd_ac" rorqual/slurm_build.sh
# make only builds what is out of date, so binaries in use are not relinked.
# RQ_COMPILER=intel builds with icpx/icx (intel/2023.2.1 swapped in for gcc);
# TREES picks the trees (default: cpu gpu gpuaware; cpu_precise = icpx with
# -fp-model=precise, i.e. without the FTZ/DAZ and fast FP model of icpx -O3):
#   sbatch --export=ALL,RQ_COMPILER=intel,TREES="cpu cpu_precise",BUILD_SCAL=$PWD/../../build_rq_intel,TARGETS="..." rorqual/slurm_build.sh
set -euo pipefail
exec 2>&1
cd "${SLURM_SUBMIT_DIR}"
module use $HOME/.modules
module load fwi/work cuda
CXXC=()
if [ "${RQ_COMPILER:-gcc}" = intel ]; then
    module load intel/2023.2.1
    CXXC=(-DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx)
fi
export PATH=$CUDA_HOME/bin:$PATH
RQ_DIR="$(pwd)/rorqual"
ROOT="$(cd ../.. && pwd)"
B="${BUILD_SCAL:-$ROOT/build_scal}"   # e.g. BUILD_SCAL=$ROOT/build_rq for a fresh tree
TARGETS="${TARGETS:-xmesh3D xgen_database xasi}"
mkdir -p "$B/tools"
echo "host $(hostname)  commit $(git -C "$ROOT" rev-parse --short HEAD)"
git -C "$ROOT" status --short -- src app CMakeLists.txt | head

build() {   # $1 = tree name, rest = cmake options
    local name=$1; shift
    echo "== $name"
    cmake -S "$ROOT" -B "$B/$name" -DCMAKE_BUILD_TYPE=Release -DWSEM_BUILD_TESTING=OFF "${CXXC[@]}" \
          -DEXECUTABLE_OUTPUT_PATH="$B/$name/bin" "$@" > "$B/$name.cmake.log" 2>&1 \
        || { tail -30 "$B/$name.cmake.log"; return 1; }
    make -C "$B/$name" -j "$SLURM_CPUS_PER_TASK" $TARGETS \
        > "$B/$name.make.log" 2>&1 || { tail -40 "$B/$name.make.log"; return 1; }
    ls -l "$B/$name/bin"
}

for t in ${TREES:-cpu gpu gpuaware}; do case $t in
    cpu)         build cpu ;;
    cpu_precise) build cpu_precise -DCMAKE_CXX_FLAGS=-fp-model=precise ;;
    gpu)         build gpu      -DWSEM_ENABLE_GPU=ON -DWSEM_CUDA_ARCH=90 ;;
    gpuaware)    build gpuaware -DWSEM_ENABLE_GPU=ON -DWSEM_ENABLE_GPU_AWARE=ON -DWSEM_CUDA_ARCH=90 ;;
esac; done

echo "== tools (kept if present: running jobs may have them loaded)"
[ -f "$B/tools/libmpi_timer.so" ] || mpicc -O2 -shared -fPIC -o "$B/tools/libmpi_timer.so" "$RQ_DIR/tools/mpi_timer.c"
[ -f "$B/tools/libftz.so" ] || cc -O2 -shared -fPIC -o "$B/tools/libftz.so" "$RQ_DIR/tools/ftz.c"
ls -l "$B/tools"
echo "== done"
