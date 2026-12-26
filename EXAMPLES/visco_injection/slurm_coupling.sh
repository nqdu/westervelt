#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=192
#SBATCH --time=06:00:00
#SBATCH --account=rrg-liuqy
#SBATCH --job-name=vi-coupling
#SBATCH --output=logs/%x-%j.out
#
# AxiSEM post-processing for the visco_injection example: transpose the boundary
# wavefields of the four moment-tensor runs, synthesize the physics-separated
# discontinuity fields on the westervelt mesh (coupling/param.yaml), and put them
# into BC_FIELD/ in westervelt's internal units.
set -euo pipefail
module add fwi/work
export OMP_NUM_THREADS=1 UCX_VFS_ENABLE=n
# numba caches its compiled functions; AxiSEMLib's source tree is not writable here
export NUMBA_CACHE_DIR="${SLURM_SUBMIT_DIR}/coupling/numba_cache"
cd "${SLURM_SUBMIT_DIR}"
RUN=axisem/SOLVER/${1:-ak135.P21}
# the transpose writes Data/disp_*.bin; skip it when every run has them
if ls "$RUN"/*/Data/disp_s.bin 2>/dev/null | wc -l | grep -qx 4; then
    echo "transposed fields present, skipping the transpose"
else
    mpirun -np 32 axisemlib transpose 4.0 "$RUN"
fi
mkdir -p coupling/OUTPUT_DIR
(cd coupling && mpirun -np $SLURM_NTASKS axisemlib coupling param.yaml)
python3 step5_scale_bc_fields.py
