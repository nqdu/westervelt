#!/bin/bash
# SIMU_TYPE 'C' of the coupled solvers against their forward run (state_replay):
#
#   bash tests/integration_tests/replay_coupled.sh <gasi|tasi> <subsample|checkpointing> <work_dir>
#
# gasi: benchmarks/regression_gasi with gravity and rotation on (fields chi, displ, w).
# tasi: EXAMPLES/thermo_acoustic_solid (fields chi, displ, theta).
# A short run: nt_dump 7, so that the last checkpoint segment is a short one, and
# a subsample interval of 5-6 steps. Both
# modes restore the forward field exactly (a replay repeats the forward run's
# operations), so the worst difference has to stay below TOL (default 1e-5) of the
# peak. Environment: BIN (solvers, default <repo>/bin), TBIN (state_replay, default
# <repo>/build_cpu/tests), NP (default 4), GPU=1 for --gpu_mode.
set -e
SOLVER=$1; MODE=$2; WORK=$3
if [ -z "$SOLVER" ] || [ -z "$MODE" ] || [ -z "$WORK" ]; then
    echo "usage: $0 <gasi|tasi> <subsample|checkpointing> <work_dir>"; exit 2
fi
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
BIN=${BIN:-$ROOT/bin}
TBIN=${TBIN:-$ROOT/build_cpu/tests}
NP=${NP:-4}
TOL=${TOL:-1e-5}
GPUFLAG=""; [ "${GPU:-0}" = "1" ] && GPUFLAG="--gpu_mode"
SETCFG="python3 $ROOT/tests/adjoint_fd/fd_tools.py setcfg DATA/config.yaml"

rm -rf "$WORK"; mkdir -p "$WORK"; cd "$WORK"
if [ "$SOLVER" = gasi ]; then
    cp -r "$ROOT/benchmarks/regression_gasi/DATA" "$ROOT/benchmarks/regression_gasi/MESH" .
    source "$ROOT/benchmarks/regression_gasi/lib.sh"
    gen_config true 6.67430e-11 "0.0, 0.0, 7.292e-5"
    NSTEP=40; F0=0.05    # subsample: NT_SAMP = 5 at dt = 0.5
else
    cp -r "$ROOT/EXAMPLES/thermo_acoustic_solid/DATA" .
    $SETCFG snapshots.enabled false
    NSTEP=60; F0=1.0     # subsample: NT_SAMP = 6 at dt = 0.02
fi
$SETCFG simulation.nstep $NSTEP
$SETCFG adjoint.save_state.type $MODE
$SETCFG adjoint.save_state.nt_dump 7          # checkpointing
$SETCFG adjoint.save_state.kernel_f0 $F0      # subsample, with points_per_period 8
mkdir -p OUTPUT_FILES

stage() {
    local name=$1; shift
    if ! "$@" > $name.log 2>&1; then echo "stage $name failed:"; tail -30 $name.log; exit 1; fi
}
stage mesh mpirun -np $NP $BIN/xmesh3D
stage database mpirun -np $NP $BIN/xgen_database
[ "$SOLVER" = gasi ] && stage grav0 mpirun -np $NP $BIN/xfwd_grav0 $GPUFLAG
stage forward mpirun -np $NP $TBIN/integration_state_replay --solver $SOLVER --simu F $GPUFLAG
stage replay mpirun -np $NP $TBIN/integration_state_replay --solver $SOLVER --simu C $GPUFLAG

grep -m1 "dumping wavefields every" forward.log || true
grep "^REPLAY" replay.log
python3 - "$TOL" replay.log <<'PY'
import re, sys
tol, ok, n = float(sys.argv[1]), True, 0
for line in open(sys.argv[2]):
    m = re.match(r'REPLAY (\S+) (\S+): peak (\S+), worst difference (\S+) of peak', line)
    if not m:
        continue
    n += 1
    peak, worst = float(m.group(3)), float(m.group(4))
    if not peak > 0 or not worst <= tol:
        print(f'  {m.group(2)}: worst {worst:.3e} of peak {peak:.3e} > {tol:g}')
        ok = False
sys.exit(0 if ok and n > 0 else 1)
PY
