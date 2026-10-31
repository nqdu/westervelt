#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-node=4
#SBATCH --time=00:30:00
#SBATCH --account=def-liuqy
#SBATCH --partition=debug
#SBATCH --job-name=asi-scal-rerun
#SBATCH --output=logs/%x-%j.out
# re-runs strong_gpu_ne160_np4, whose first attempt died silently in xmesh3D
# while "writing HDF5 mesher file" (1 and 2 GPUs on the same mesh were fine)
set -uo pipefail
module use $HOME/.modules
module load fwi/work cuda
export PATH=$CUDA_HOME/bin:$PATH OMP_NUM_THREADS=1 UCX_VFS_ENABLE=n
exec 2>&1
cd "${SLURM_SUBMIT_DIR}"; source ./lib.sh
mv cases/strong_gpu_ne160_np4 cases_failed_strong_gpu_ne160_np4 2>/dev/null
run_case strong_gpu_ne160_np4 160 4 gpu 500 || echo "   CASE FAILED again"
echo "== done"
