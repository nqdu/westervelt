#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-node=4
#SBATCH --time=00:35:00
#SBATCH --account=def-liuqy
#SBATCH --partition=debug
#SBATCH --job-name=wsem-gasi-multirank
#SBATCH --output=%x-%j.out
#
# GASI on GPU at more than one rank: the full regression at NP=2 plus a plain
# NP=4 run.
#
# This exists because xgasi used to abort at NP>=2 on GPU. The cause was a
# kernel launched with gridDim.x == 0 on a rank that held no work of that kind
# (no shared dofs of that physics, no source element, no dofs of that field).
# Such a launch is invalid and the error is STICKY, so it surfaced in the next
# unrelated CUDA call -- and thrust reported it as "cudaErrorInvalidDevice:
# invalid device ordinal", which is not what it was. Every launcher now guards
# its own grid; this job is what keeps that from regressing.
set -e
module use $HOME/.modules
module load fwi/work cuda
export PATH=$CUDA_HOME/bin:$PATH
export OMP_NUM_THREADS=1
exec 2>&1

ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
cd "$ROOT"

echo "=================== full GASI regression on GPU (NP=2) ==================="
NP=2 BIN="$ROOT/build_gpu/bin" GPU=1 bash benchmarks/regression_gasi/run.sh || echo "REGRESSION FAILED"

echo
echo "=================== NP=4 on GPU ==================="
cd "$ROOT/benchmarks/regression_gasi"
mpirun -np 4 "$ROOT/bin/xmesh3D"       > /dev/null
mpirun -np 4 "$ROOT/bin/xgen_database" > /dev/null
# the reference field is partition-dependent: run.sh left gravity ENABLED and a
# gravity_field_gasi.h5 written for the NP=2 partition, so it has to be
# regenerated at this rank count or xgasi rejects it on global dimensions
rm -f OUTPUT_FILES/grav0.rank*.txt
mpirun -np 4 "$ROOT/build_gpu/bin/xfwd_grav0" --gpu_mode > np4_grav0.log 2>&1
if mpirun -np 4 "$ROOT/build_gpu/bin/xgasi" --gpu_mode > np4.log 2>&1; then
    echo "  NP=4 GPU: PASS"; grep -E "max norm displacement" np4.log | tail -1
else
    echo "  NP=4 GPU: FAIL"; tail -15 np4.log
fi
