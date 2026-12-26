#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=192
#SBATCH --time=01:00:00
#SBATCH --account=rrg-liuqy
#SBATCH --job-name=vi-axisem-mesher
#SBATCH --output=logs/%x-%j.out
#
# AxiSEM mesher for the visco_injection example: ak135 smoothed (vp, vs, rho and
# 1/Q, model/ak135.smooth.bm), DOMINANT_PERIOD 3 s, 4 x 8 slices. The mesh is
# moved to axisem/SOLVER/MESHES/ak135_smooth_3s.
set -euo pipefail
module add fwi/work
export OMP_NUM_THREADS=${SLURM_NTASKS:-192}
cd "${SLURM_SUBMIT_DIR}/axisem/MESHER"
cp ../../model/ak135.smooth.bm .
./submit.csh
sleep 10
while pgrep -u "$USER" -x xmesh > /dev/null; do sleep 10; done
tail -5 OUTPUT
./movemesh.csh ak135_smooth_3s
