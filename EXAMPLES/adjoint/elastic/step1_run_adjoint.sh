#!/bin/bash
# Sensitivity kernels of a waveform (l2) and a cross-correlation traveltime (cc) misfit.
#
# The "observed" data come from the model with TRUE_PERT added (a smooth bump in
# ln m), the synthetics from the starting model. Each misfit's adjoint sources go to
# OUTPUT_FILES (misfit.py), and its adjoint run leaves the kernels in KL/frechet_<misfit>.h5.
# The same model and perturbation as tests/adjoint_fd/elastic, whose finite-difference
# check these kernels pass.
set -e
NP=${NP:-4}
SOLVER=xfwd_el
SEIS="el:semd"                      # <file suffix>:<measure> per seismogram file
MAX_LAG=1.0                         # cc search range, seconds
TRUE_PERT="solid:mu:0.06:3:3:-4:5"  # group:param:dlnm:cx:cy:cz:radius of the "observed" model
TOOLS="python3 ../../../tests/adjoint_fd/fd_tools.py"
MISFIT="python3 ../../../tests/adjoint_fd/misfit.py"
CFG=DATA/config.yaml

mkdir -p OUTPUT_FILES OBS KL LOG
run() {    # run a stage, its output to LOG/<name>.log
    local name=$1; shift
    echo "== $name"
    "$@" > LOG/$name.log 2>&1 || { tail -40 LOG/$name.log; exit 1; }
}

run mesh     mpirun -np $NP ./bin/xmesh3D
run database mpirun -np $NP ./bin/xgen_database
cp OUTPUT_FILES/database.h5 OUTPUT_FILES/database_init.h5

# observed data: the perturbed model
for tp in $TRUE_PERT; do
    IFS=: read -r g p a cx cy cz r <<< "$tp"
    $TOOLS perturb --db OUTPUT_FILES/database.h5 --mesh OUTPUT_FILES/mesh.h5 \
        --group $g --param $p --eps=$a --center $cx $cy $cz --radius $r
done
$TOOLS setcfg $CFG adjoint.save_state.type none
run observed mpirun -np $NP ./bin/$SOLVER
cp OUTPUT_FILES/seismograms_*.h5 OBS/

# synthetics, saving the forward state for the adjoint runs
cp OUTPUT_FILES/database_init.h5 OUTPUT_FILES/database.h5
$TOOLS setcfg $CFG adjoint.save_state.type checkpointing
run synthetic mpirun -np $NP ./bin/$SOLVER

for type in l2 cc; do
    for sm in $SEIS; do
        suf=${sm%%:*}; meas=${sm##*:}
        run misfit_${type}_$suf $MISFIT --type $type --measure $meas --max_lag $MAX_LAG \
            --syn OUTPUT_FILES/seismograms_$suf.h5 --obs OBS/seismograms_$suf.h5
        grep total OUTPUT_FILES/misfit.txt | sed "s/^/   $type $suf: /"
    done
    run adjoint_$type mpirun -np $NP ./bin/$SOLVER --adjoint
    cp OUTPUT_FILES/frechet.h5 KL/frechet_$type.h5
done
