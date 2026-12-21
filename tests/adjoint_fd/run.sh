#!/bin/bash
# Finite-difference check of the adjoint kernels (src/adjoint) and the misfits (misfit.py).
#
#   bash tests/adjoint_fd/run.sh <case> <work_dir>        case = elastic | acoustic | asi
#
# For each misfit (l2, cc) the kernel's prediction of d chi/d eps, sum K b dV, is
# compared with the central difference (chi(m e^{+eps b}) - chi(m e^{-eps b}))/(2 eps)
# of a smooth bump b, one parameter at a time. The "observed" data come from the model
# with the case's TRUE_PERT. A case.sh may also set DATA_FROM (use another case's
# DATA), CFG_SET / MESH_SET (config.yaml / mesh.yaml keys to override, "key value" each),
# MISFIT_OPTS (more misfit.py options), CHECK_SLS=1 (attenuation: the test's own factors
# match the database's), a per-parameter amplitude group:param:eps in FD_PARAMS (Q
# kernels take an additive Q^-1 one), and the
# functions case_setup (run in <work_dir> after DATA is copied, e.g. to build an
# external MESH), after_database (after xgen_database, e.g. the GASI reference
# gravity stage) and after_model_change (after every change of database.h5, e.g.
# to recompute that reference for the perturbed model). Environment:
#   BIN          directory of the binaries (default <repo>/bin)
#   NP           MPI ranks (default 4)
#   GPU          1: run the solvers with --gpu_mode (BIN must be a GPU build)
#   SAVE_STATE   adjoint.save_state.type of the forward run (default checkpointing)
#   SCHEME       simulation.time_scheme (default Newmark)
#   EPS          bump amplitude in ln(m) (default 0.02)
#   TOL          relative tolerance of each comparison (default 0.05)
#   BOUNDARY     1: also compute the interface kernels, checked for finiteness only
#   COMPARE_ONLY 1: only redo the comparisons of an earlier run in <work_dir>
# A comparison passes within TOL of the central difference, or within 1% of the largest
# central difference of the same misfit (fd_tools.py checktable). Exits non-zero if
# any comparison fails.
set -e

CASE=$1
WORK=$2
if [ -z "$CASE" ] || [ -z "$WORK" ]; then
    echo "usage: $0 <elastic|acoustic|asi> <work_dir>"; exit 2
fi
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
BIN=${BIN:-$ROOT/bin}
NP=${NP:-4}
SAVE_STATE=${SAVE_STATE:-checkpointing}
SCHEME=${SCHEME:-Newmark}
EPS=${EPS:-0.02}
TOL=${TOL:-0.05}
GPUFLAG=""
[ "${GPU:-0}" = "1" ] && GPUFLAG="--gpu_mode"
TOOLS="python3 $HERE/fd_tools.py"

source "$HERE/$CASE/case.sh"

if [ "${COMPARE_ONLY:-0}" = "1" ]; then
    # re-evaluate the comparisons of an earlier run of this script, no simulation
    cd "$WORK"
else
rm -rf "$WORK"
mkdir -p "$WORK"
cp -r "$HERE/${DATA_FROM:-$CASE}/DATA" "$WORK/"
cd "$WORK"
mkdir -p OUTPUT_FILES OBS KL LOG
if declare -F case_setup > /dev/null; then case_setup; fi

CFG=DATA/config.yaml
$TOOLS setcfg $CFG simulation.time_scheme "$SCHEME"
for kv in "${CFG_SET[@]}"; do
    $TOOLS setcfg $CFG "${kv%% *}" "${kv#* }"
done
for kv in "${MESH_SET[@]}"; do
    $TOOLS setcfg DATA/mesh.yaml "${kv%% *}" "${kv#* }"
done
[ "${BOUNDARY:-0}" = "1" ] && $TOOLS setcfg $CFG adjoint.boundary_kernels true

# run a stage, its output to LOG/<name>.log; on failure show the end of the log
stage() {
    local name=$1; shift
    if ! "$@" > LOG/$name.log 2>&1; then
        echo "stage $name failed:"; tail -40 LOG/$name.log; exit 1
    fi
}

model_changed() {
    if declare -F after_model_change > /dev/null; then after_model_change; fi
}

forward() {    # $1 = log name, $2 = save_state type
    $TOOLS setcfg $CFG adjoint.save_state.type "$2"
    stage "$1" mpirun -np $NP $BIN/$SOLVER $GPUFLAG
}

# misfit of the current OUTPUT_FILES seismograms against OBS for misfit $1,
# summed over the seismogram files into $2; leaves the adjoint sources in OUTPUT_FILES
misfit() {
    local type=$1 out=$2 files=""
    for sm in $SEIS; do
        local suf=${sm%%:*} meas=${sm##*:}
        stage misfit_$type python3 $HERE/misfit.py --type $type --measure $meas \
            --syn OUTPUT_FILES/seismograms_$suf.h5 --obs OBS/seismograms_$suf.h5 --max_lag $MAX_LAG $MISFIT_OPTS
        cp OUTPUT_FILES/misfit.txt LOG/misfit_${type}_$suf.txt
        cp OUTPUT_FILES/misfit.txt "${out%.txt}_$suf.txt"   # per trace, kept per run
        files="$files LOG/misfit_${type}_$suf.txt"
    done
    $TOOLS total "$out" $files
}

perturb() {    # group param eps cx cy cz radius
    $TOOLS perturb --db OUTPUT_FILES/database.h5 --mesh OUTPUT_FILES/mesh.h5 \
        --group $1 --param $2 --eps=$3 --center $4 $5 $6 --radius $7
}

echo "== $CASE: NP=$NP SAVE_STATE=$SAVE_STATE SCHEME=$SCHEME EPS=$EPS ${GPUFLAG}"
stage mesh mpirun -np $NP $BIN/xmesh3D
stage database mpirun -np $NP $BIN/xgen_database
if declare -F after_database > /dev/null; then after_database; fi
cp OUTPUT_FILES/database.h5 db0.h5
[ "${CHECK_SLS:-0}" = "1" ] && $TOOLS checksls db0.h5

# observed data
for tp in $TRUE_PERT; do
    IFS=: read -r g p a cx cy cz r <<< "$tp"
    perturb $g $p $a $cx $cy $cz $r
done
model_changed
forward obs none
cp OUTPUT_FILES/seismograms_*.h5 OBS/

# synthetics with the forward state saved, then one adjoint run per misfit
cp db0.h5 OUTPUT_FILES/database.h5
model_changed
forward syn "$SAVE_STATE"
for type in l2 cc; do
    misfit $type LOG/chi0_$type.txt
    stage adjoint_$type mpirun -np $NP $BIN/$SOLVER --adjoint $GPUFLAG
    cp OUTPUT_FILES/frechet.h5 KL/frechet_$type.h5
    echo "$type misfit of the starting model: $($TOOLS misfit LOG/chi0_$type.txt)"
done
if [ "${BOUNDARY:-0}" = "1" ]; then
    $TOOLS finite KL/frechet_l2.h5
fi

# central differences, one parameter at a time
for gp in $FD_PARAMS; do
    IFS=: read -r g p peps <<< "$gp"
    peps=${peps:-$EPS}
    bvar=BUMP_$g; read -r cx cy cz r <<< "${!bvar}"
    for sgn in plus minus; do
        e=$peps; [ $sgn = minus ] && e=-$peps
        cp db0.h5 OUTPUT_FILES/database.h5
        perturb $g $p $e $cx $cy $cz $r
        model_changed
        forward fd_${g}_${p}_$sgn none
        for type in l2 cc; do misfit $type LOG/chi_${g}_${p}_${type}_$sgn.txt; done
    done
done
cp db0.h5 OUTPUT_FILES/database.h5
model_changed
fi   # COMPARE_ONLY

# the kernel's prediction of every central difference, then all the comparisons
: > LOG/fd_table.txt
for type in l2 cc; do
    for gp in $FD_PARAMS; do
        IFS=: read -r g p peps <<< "$gp"
        peps=${peps:-$EPS}
        bvar=BUMP_$g; read -r cx cy cz r <<< "${!bvar}"
        pred=$($TOOLS predict --kernel KL/frechet_$type.h5 --mesh OUTPUT_FILES/mesh.h5 \
               --group $g --param $p --center $cx $cy $cz --radius $r)
        echo "$type $g/$p $pred LOG/chi_${g}_${p}_${type}_plus.txt LOG/chi_${g}_${p}_${type}_minus.txt $peps" >> LOG/fd_table.txt
    done
done
status=0
$TOOLS checktable LOG/fd_table.txt --tol $TOL || status=1
[ $status = 0 ] && echo "== $CASE: ALL OK" || echo "== $CASE: FAILED"
exit $status
