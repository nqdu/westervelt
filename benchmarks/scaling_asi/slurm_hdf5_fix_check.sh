#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-node=4
#SBATCH --time=00:40:00   # 4 GPUs x 40 min = 160 GPU-min, under the 180 cap
#SBATCH --account=def-liuqy
#SBATCH --partition=debug
#SBATCH --job-name=asi-hdf5-fix
#SBATCH --output=logs/%x-%j.out
# Check of send_large()/recv_large() in src/share/io/hdf5io.cpp: the 2.3M-element
# mesh on 2 and 4 GPUs, whose per-rank jacomat slab (5.2 and 2.6 GB) overflowed
# the int MPI count before. Correct means the same field as on 1, 8 and 16 GPUs
# (max norm displacement 2646.15 at step 500). Then the GASI regression, which
# goes through the same code with small messages.
set -uo pipefail
module use $HOME/.modules
module load fwi/work cuda
export PATH=$CUDA_HOME/bin:$PATH OMP_NUM_THREADS=1 UCX_VFS_ENABLE=n
exec 2>&1
cd "${SLURM_SUBMIT_DIR}"; source ./lib.sh
for np in 2 4; do
    run_case strong_gpu_ne160_np$np 160 $np gpu 500 || echo "   CASE FAILED: np=$np"
    echo "      max norm displacement at the end: $(grep 'max norm displacement' cases/strong_gpu_ne160_np$np/run_asi.log | tail -1)"
done
echo "      reference (1 GPU): $(grep 'max norm displacement' cases/strong_gpu_ne160_np1/run_asi.log | tail -1)"
echo "== GASI regression, CPU, NP=2"
NP=2 BIN=$ROOT/bin bash $ROOT/benchmarks/regression_gasi/run.sh 2>&1 | grep -E "^==|worst|regression_gasi" | cut -c1-160
echo "== done"
