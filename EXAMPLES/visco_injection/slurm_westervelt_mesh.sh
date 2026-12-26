#!/bin/bash
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=192
#SBATCH --time=00:30:00
#SBATCH --account=rrg-liuqy
#SBATCH --job-name=vi-wsem-mesh
#SBATCH --output=logs/%x-%j.out
#
# westervelt mesh of the visco_injection example: mesh, database, bend onto the
# sphere, then sources/receivers. The number of ranks fixes the partition, and so
# the BC_FIELD files: keep it for the solver (slurm_westervelt_solve.sh).
set -euo pipefail
module add fwi/work
export OMP_NUM_THREADS=1 UCX_VFS_ENABLE=n
cd "${SLURM_SUBMIT_DIR}"
mpirun -np $SLURM_NTASKS ./bin/xmesh3D       > logs/run_mesh.log
mpirun -np $SLURM_NTASKS ./bin/xgen_database > logs/run_db.log
mpirun -np $SLURM_NTASKS ./bin/xcube2sph     > logs/run_cube2sph.log
cp DATA/receivers.in.geo DATA/receivers.in
./bin/xtrans_src_rec > logs/run_trans.log
grep -E "Maximum Frequency|Recommended Time" logs/run_db.log
