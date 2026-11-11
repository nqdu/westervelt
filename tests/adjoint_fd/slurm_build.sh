#!/bin/bash
#SBATCH --account=rrg-liuqy
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --gpus-per-node=nvidia_h100_80gb_hbm3_1g.10gb:1
#SBATCH --time=01:30:00
#SBATCH --job-name=wsem-adj-build
#SBATCH --output=%x-%j.out
#
# Rebuild the CPU (build_cpu -> bin/) and GPU (build_gpu -> build_gpu/bin) trees on a
# GPU node, so -march=native matches the nodes the tests run on, then run the host
# unit tests the adjoint work touches.
#   sbatch tests/adjoint_fd/slurm_build.sh
set -e
module use $HOME/.modules
module load fwi/work cuda
export PATH=$CUDA_HOME/bin:$PATH
export OMP_NUM_THREADS=1
ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}"
cd "$ROOT"

for b in build_cpu build_gpu; do
    echo "=== $b"
    if ! (cd $b && cmake . > cmake.log 2>&1 && make -j ${SLURM_CPUS_PER_TASK:-16} > make.log 2>&1); then
        tail -n 60 $b/cmake.log $b/make.log; exit 1
    fi
    grep -i "warning" $b/make.log | grep -i "adjoint" | head -20 || true
done

echo "=== unit tests (host)"
cd build_cpu
ctest --output-on-failure -R "unit_cij_kernel_rotation|unit_frechet|unit_reconstruction|unit_config"
python3 "$ROOT/tests/adjoint_fd/misfit.py" --selftest
