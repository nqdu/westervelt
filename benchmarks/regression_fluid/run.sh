#!/bin/bash
# Fluid regression baseline for westervelt-global.
#
# Runs the small acoustic case in benchmarks/regression_fluid and verifies that
# the numerical content of the seismograms is identical to the baseline
# recorded from the unmodified westervelt code before the elasto-gravity work
# started (benchmarks/regression_fluid/baseline_digest.txt). Any change to the
# guarded kernels must keep this case (Omega = 0, G = 0) bit for bit.
#
# The digest is over the raw dataset arrays, not the HDF5 file bytes: HDF5
# layout (chunk allocation, metadata order) is not reproducible across runs.
set -e

NP=${NP:-2}
BIN=../../bin
DIGEST=$(cat baseline_digest.txt)

mpirun -np ${NP} ${BIN}/xmesh3D
mpirun -np ${NP} ${BIN}/xgen_database
mpirun -np ${NP} ${BIN}/xfwd_ac

python3 check_seismograms.py OUTPUT_FILES/seismograms_ac.h5 "${DIGEST}"
echo "regression_fluid: OK"
