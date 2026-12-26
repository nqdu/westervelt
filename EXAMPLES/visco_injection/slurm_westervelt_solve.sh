#!/bin/bash
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=192
#SBATCH --time=01:00:00
#SBATCH --account=rrg-liuqy
#SBATCH --job-name=vi-wsem-solve
#SBATCH --output=logs/%x-%j.out
#
# westervelt (xfwd_el) for the visco_injection example, driven by BC_FIELD/. Must
# use the rank count of slurm_westervelt_mesh.sh (the BC files follow the partition).
set -euo pipefail
module add fwi/work
export OMP_NUM_THREADS=1 UCX_VFS_ENABLE=n
cd "${SLURM_SUBMIT_DIR}"
mpirun -np $SLURM_NTASKS ./bin/xfwd_el > logs/run_solve.log
tail -5 logs/run_solve.log
