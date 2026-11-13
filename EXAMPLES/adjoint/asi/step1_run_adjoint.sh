#!/bin/bash
# Sensitivity kernels of a waveform (l2) and a cross-correlation traveltime (cc) misfit.
#
# The synthetics come from the model of tests/adjoint_fd/asi, the "observed" data are
# the synthetics delayed by NSHIFT (default 15) time steps, TSHIFT = NSHIFT dt seconds
# (../shift_seismograms.py, d(t) = s(t - TSHIFT)),
# so cc should measure dT = TSHIFT on every trace. Each misfit's adjoint sources go to
# OUTPUT_FILES (misfit.py), and its adjoint run leaves the kernels in KL/frechet_<misfit>.h5.
# BIN (default ./bin) is the directory of the binaries.
set -e
NP=${NP:-4}
BIN=${BIN:-./bin}
SOLVER=xasi
SEIS="ac:semp"                      # <file suffix>:<measure> per seismogram file
MAX_LAG=0.6                         # cc search range, seconds
MOPTS=${MOPTS:-"--tmin 9.0 --tmax 12.2 --taper 0.6"}   # misfit.py options: a window around the direct P wave, 10.6 s
NSHIFT=${NSHIFT:-15}                # delay of the data, in samples of the seismograms (dt = 0.03 s)
TOOLS="python3 ../../../tests/adjoint_fd/fd_tools.py"
MISFIT="python3 ../../../tests/adjoint_fd/misfit.py"
SHIFT="python3 ../shift_seismograms.py"
CFG=DATA/config.yaml

mkdir -p OUTPUT_FILES OBS KL LOG
run() {    # run a stage, its output to LOG/<name>.log
    local name=$1; shift
    echo "== $name"
    "$@" > LOG/$name.log 2>&1 || { tail -40 LOG/$name.log; exit 1; }
}

run mesh     mpirun -np $NP $BIN/xmesh3D
run database mpirun -np $NP $BIN/xgen_database

# synthetics, saving the forward state for the adjoint runs
$TOOLS setcfg $CFG adjoint.save_state.type checkpointing
run synthetic mpirun -np $NP $BIN/$SOLVER

# observed data: the synthetics delayed by NSHIFT samples, TSHIFT seconds
for sm in $SEIS; do
    suf=${sm%%:*}
    $SHIFT OUTPUT_FILES/seismograms_$suf.h5 OBS/seismograms_$suf.h5 --nshift $NSHIFT
done
TSHIFT=$(python3 -c "import h5py, numpy, sys; \
print(round(float(numpy.ravel(h5py.File(sys.argv[1], 'r').attrs['header/delta'])[0]) * $NSHIFT, 6))" \
         OUTPUT_FILES/seismograms_${SEIS%%:*}.h5)
echo "   data delayed by $NSHIFT samples, TSHIFT = $TSHIFT s"

for type in l2 cc; do
    for sm in $SEIS; do
        suf=${sm%%:*}; meas=${sm##*:}
        run misfit_${type}_$suf $MISFIT --type $type --measure $meas --max_lag $MAX_LAG $MOPTS \
            --syn OUTPUT_FILES/seismograms_$suf.h5 --obs OBS/seismograms_$suf.h5
        grep total OUTPUT_FILES/misfit.txt | sed "s/^/   $type $suf: /"
        if [ $type = cc ]; then    # the measured delays, next to the one put in
            awk -v t=$TSHIFT '!/^#/ && NF == 3 {printf "   cc %s: dT = %.4f (TSHIFT %s)\n", $1, $3, t}' \
                OUTPUT_FILES/misfit.txt
        fi
    done
    # the solid has no receiver, but xasi --adjoint reads its (empty) adjoint source file
    cp OUTPUT_FILES/seismograms_el.h5 OUTPUT_FILES/seismograms_adj_el.h5
    run adjoint_$type mpirun -np $NP $BIN/$SOLVER --adjoint
    cp OUTPUT_FILES/frechet.h5 KL/frechet_$type.h5
done
