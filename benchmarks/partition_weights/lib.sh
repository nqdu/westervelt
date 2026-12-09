#!/bin/bash
# Per-element cost of each element type, for the METIS weights in
# src/generate_mesh/metis_interface.cpp. Sourced by slurm_measure.sh.
#
# Every configuration is one ~10k-element mesh (NE=26 box of the scaling
# studies: 120 x 120 x 67.5 km, 26 x 26 x 15 elements) solved by one rank.
# "Loaded" runs put 192 independent copies on one node, one per core, pinned
# with taskset: a full node's memory bandwidth, cache and clock, as in
# production, without communication or load imbalance. "Solo" runs one copy.
#
#   prepare <dir> <el|ac|asi> <pml thickness, 0 = no absorbing layer> <bin dir>
#   run_copies <dir> <solver> <ncopies> <tag>  -> <dir>/times_<tag>.txt, one
#        time per step (s, after the 5 warm-up steps) per copy

BENCH="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ROOT="$(cd "$BENCH/.." && pwd)"
NE=26
NSTEP=500

prepare() {
    local dir=$1 phys=$2 t=$3 bin=$4
    rm -rf "$dir"; mkdir -p "$dir/OUTPUT_FILES"
    (
        cd "$dir" || exit 1
        export CPU_BIN=$bin CURV=0
        [[ "$bin" == *curv* ]] && CURV=1   # curvilinear build: xcube2sph + xtrans_src_rec
        if [ "$phys" = asi ]; then
            source "$BENCH/scaling_asi/lib.sh"
            cp -r "$EXAMPLE/DATA" .
            gen_mesh_yaml $NE
        else
            PHYSICS=$phys; source "$BENCH/scaling_single_lib.sh"
            cp -r "$EXAMPLE/DATA" .
            gen_data $NE
        fi
        PML_T=$t apply_pml   # from the scaling libs: PML on the sides and the bottom
        set_config 0.05 $NSTEP
        "$bin/xmesh3D" > run_mesh.log 2>&1 || exit 1
        "$bin/xgen_database" > run_db.log 2>&1 || exit 1
        curv_stage $phys || exit 1
        dt=$(python3 -c "
import re; m = re.search(r'Recommended Time Step (\S+)', open('run_db.log').read())
print(f'{float(m.group(1)) * 0.05 / 0.0667548:.6g}')")
        set_config "$dt" $NSTEP
        echo "phys=$phys ne=$NE pml=$t bin=$bin dt=$dt" > case.txt
    )
}

step_time() {   # $1 = solver log -> time per step after the 5 warm-up steps
    python3 - "$1" $NSTEP <<'PY'
import re, sys
log = open(sys.argv[1]).read()
tot = float(re.findall(r"time elapsed = (\S+)", log)[-1])
avg5 = float(re.findall(r"each step is (\S+) seconds", log)[0])
n = int(sys.argv[2])
print((tot - 5 * avg5) / (n - 5))
PY
}

run_copies() {
    local dir=$1 solver=$2 n=$3 tag=$4
    local base="/dev/shm/pw_${SLURM_JOB_ID:-x}_$tag"
    rm -rf "$base"; mkdir -p "$base"
    # one copy of the databases per process: each run writes into OUTPUT_FILES
    for ((i = 0; i < n; i++)); do
        mkdir -p "$base/$i"; cp -r "$dir/DATA" "$dir/OUTPUT_FILES" "$base/$i/"
    done
    for ((i = 0; i < n; i++)); do
        ( cd "$base/$i" && taskset -c $i "$solver" > solve.log 2>&1 ) &
    done
    wait
    : > "$dir/times_$tag.txt"
    for ((i = 0; i < n; i++)); do
        if grep -q "time elapsed" "$base/$i/solve.log"; then
            step_time "$base/$i/solve.log" >> "$dir/times_$tag.txt"
        else
            echo "copy $i FAILED:"; tail -5 "$base/$i/solve.log"
        fi
    done
    cp "$base/0/solve.log" "$dir/solve_$tag.log"
    rm -rf "$base"
}

# ---- second pass: timing window, mixed loads, perf under load ----------------
# Steps W0..W1 only: every copy is still running then (the slowest copy takes
# ~15% longer than the fastest), so the node stays fully loaded throughout.
W0=50; W1=350

window_time() {   # $1 = solver log -> time per step over steps W0..W1
    python3 - "$1" $W0 $W1 <<'PY'
import re, sys
log = open(sys.argv[1]).read()
w0, w1 = int(sys.argv[2]), int(sys.argv[3])
pts = {int(n): float(a) for n, a in
       re.findall(r"finished (\d+) out of \d+.*?\naverage running time for each step is (\S+)", log)}
print((pts[w1] * w1 - pts[w0] * w0) / (w1 - w0))
PY
}

# run_mix <tag> <dir:solver> [<dir:solver> ...]: 192 copies on one node, the
# configurations interleaved core by core (core i runs configuration i mod k),
# so each chiplet holds all of them. PERF_CORES (e.g. "0 48 96 144") also get
# perf record. Writes <dir>/wtimes_<tag>.txt: the windowed time of each copy.
run_mix() {
    local tag=$1; shift
    local cfgs=("$@") k=$# n=192 i
    local base="/dev/shm/pw_${SLURM_JOB_ID:-x}_$tag"
    rm -rf "$base"; mkdir -p "$base"
    for ((i = 0; i < n; i++)); do
        local d=${cfgs[i % k]%%:*}
        mkdir -p "$base/$i"; cp -r "$d/DATA" "$d/OUTPUT_FILES" "$base/$i/"
        # a running average every 50 steps, for the window
        sed -i -E "s/^(\s*stability_check_interval:\s*)[0-9]+/\150/" "$base/$i/DATA/config.yaml"
    done
    for ((i = 0; i < n; i++)); do
        local d=${cfgs[i % k]%%:*} s=${cfgs[i % k]##*:}
        if [[ " ${PERF_CORES:-} " == *" $i "* ]]; then
            ( cd "$base/$i" && taskset -c $i perf record -F 999 -q -o "$d/perf_${tag}_$i.data" -- "$s" > solve.log 2>&1 ) &
        else
            ( cd "$base/$i" && taskset -c $i "$s" > solve.log 2>&1 ) &
        fi
    done
    wait
    for c in "${cfgs[@]}"; do : > "${c%%:*}/wtimes_$tag.txt"; done
    for ((i = 0; i < n; i++)); do
        local d=${cfgs[i % k]%%:*}
        if grep -q "time elapsed" "$base/$i/solve.log"; then
            window_time "$base/$i/solve.log" >> "$d/wtimes_$tag.txt"
        else
            echo "copy $i ($d) FAILED:"; tail -5 "$base/$i/solve.log"
        fi
    done
    rm -rf "$base"
}
