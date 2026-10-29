#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=96
#SBATCH --cpus-per-task=1
#SBATCH --gpus-per-node=4   # unused: this cluster has no GPU-less nodes
#SBATCH --time=00:30:00
#SBATCH --account=def-liuqy
#SBATCH --job-name=gasi-scal-rerun
#SBATCH --output=logs/%x-%j.out
# no --partition: the submit filter routes whole-node jobs to compute_full_node
#
# Re-run of weak_cpu_ne19_np32. Its first attempt died at MPI start-up, in a
# UCX helper thread (libucs_fuse -> getpwuid -> getenv, a race inside the MPI
# library, before the solver had done anything). UCX_VFS_ENABLE=n turns that
# thread off.
set -uo pipefail
module use $HOME/.modules
module load fwi/work
export OMP_NUM_THREADS=1
export UCX_VFS_ENABLE=n
exec 2>&1
cd "${SLURM_SUBMIT_DIR}"
source ./lib.sh
run_case weak_cpu_ne19_np32 19 32 cpu 15 || echo "   CASE FAILED"
echo "== done"
