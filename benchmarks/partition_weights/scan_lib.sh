#!/bin/bash
# Partitioned runs for the weight scan: one case = mesh (scan mesher, weights
# from WSEM_W_* in the environment), database and solver, at NP ranks on the
# NE mesh of the scaling studies. Sourced by slurm_scan_*.sh.
#   scan <el|ac|asi> <cart|curv> <name> <pml thickness> [VAR=value ...]
# Fixed for every case (the values asked for): default 10, porous 30, gravity 5,
# fluid 10, discon factor on fluid-solid pairs only.
ROOTW="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SCAN_NE=${SCAN_NE:-151}; SCAN_NP=${SCAN_NP:-192}; SCAN_NSTEP=${SCAN_NSTEP:-300}
declare -A SCAN_BIN=([cart]="$ROOTW/build_scan/binall" [curv]="$ROOTW/build_scan_curv/binall")

scan() {
    local phys=$1 build=$2 name=$3 t=$4; shift 4
    (
        export WSEM_W_DEFAULT=10 WSEM_W_POROUS=30 WSEM_W_GRAVITY=5 WSEM_W_FLUID=10 \
               WSEM_W_DISCON_ALL=0 WSEM_W_DISCON=1.18 "$@"
        export CPU_BIN="${SCAN_BIN[$build]}" PML_T=$t CASES_DIR="$SCAN_CASES/$build" CURV=0
        [ "$build" = curv ] && export CURV=1   # xcube2sph + xtrans_src_rec
        if [ "$phys" = asi ]; then
            source "$ROOTW/benchmarks/scaling_asi/lib.sh"
            run_case "$name" $SCAN_NE $SCAN_NP cpu $SCAN_NSTEP
        else
            PHYSICS=$phys; source "$ROOTW/benchmarks/scaling_single_lib.sh"
            run_case "$name" $SCAN_NE $SCAN_NP $SCAN_NSTEP
        fi
        [ $? -eq 0 ] || { echo "   CASE FAILED: $name"; exit 1; }
        echo "   $(grep -h 'partition weights' "$CASES_DIR/$name/run_mesh.log" | head -1)"
        echo "   $(grep -h 'Max Imbalance' "$CASES_DIR/$name/run_mesh.log")"
    )
}
