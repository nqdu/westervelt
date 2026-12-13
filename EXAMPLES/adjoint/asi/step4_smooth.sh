#!/bin/bash
# Smooth the kernels of step1 with bin/xpde_smooth (docs/adjoint.md, "Smoothing kernels"):
# Gaussian widths SIGMA_X SIGMA_Y SIGMA_Z (default 3 3 2, mesh units = km here), the
# fluid and the solid each on its own, KL/frechet_<misfit>.h5 -> KL/frechet_<misfit>_smooth.h5.
# Same mesh and number of ranks as step1. BIN (default ./bin) is the directory of the
# binaries; GPU=1 adds --gpu_mode.
set -e
BIN=${BIN:-./bin}
SIGMA=${SIGMA:-"3 3 2"}
NAMES=${NAMES:-kappa,mu,rho}
meshfile=./OUTPUT_FILES/mesh.h5
NP=$(h5dump -a'nprocs' $meshfile | grep : | cut -d':' -f2)
FLAGS=""
[ "${GPU:-0}" = 1 ] && FLAGS="--gpu_mode"

mkdir -p LOG
for misfit in l2 cc; do
    echo "== smooth $misfit"
    mpirun -np $NP $BIN/xpde_smooth $SIGMA $NAMES KL/frechet_$misfit.h5 KL/frechet_${misfit}_smooth.h5 \
        $FLAGS > LOG/smooth_$misfit.log 2>&1 || { tail -30 LOG/smooth_$misfit.log; exit 1; }
    grep "min/max" LOG/smooth_$misfit.log
done
