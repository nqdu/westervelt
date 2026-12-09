#!/bin/bash
# Validation of the chosen weights: the scaling cases of scaling_asi/trillium_cpu
# with old (repository) and new weights, through the scan mesher (scan_lib.sh).
#   vrun <el|ac|asi> <cart|curv> <old|new> <pml thickness> <name> <ne> <np>
# New weights: fluid 10, elastic 14, gravity 5, default 10, porous 30,
# PML x3.0 (Cartesian) / x5.5 (curvilinear), discon x1.2 on fluid-solid pairs only.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/scan_lib.sh"
vrun() {
    local phys=$1 build=$2 w=$3 t=$4 name=$5 ne=$6 np=$7 pml=3.0
    [ "$build" = curv ] && pml=5.5
    local cfg="${phys}_pml${t}_${build}"
    local old=(WSEM_W_SOLID=40 WSEM_W_PML=5.5 WSEM_W_DISCON=1.2 WSEM_W_DISCON_ALL=1 WSEM_W_DEFAULT=40 WSEM_W_POROUS=60)
    local new=(WSEM_W_SOLID=14 WSEM_W_PML=$pml WSEM_W_DISCON=1.2 WSEM_W_DISCON_ALL=0 WSEM_W_DEFAULT=10 WSEM_W_POROUS=30)
    local -n ws=$w
    # scan() puts cases in $SCAN_CASES/<build>/<name>
    SCAN_CASES="$VAL_DIR/$cfg/$w" SCAN_NE=$ne SCAN_NP=$np SCAN_NSTEP=500 \
        scan $phys $build "$name" $t "${ws[@]}"
}
