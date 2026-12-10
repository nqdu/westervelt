#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=64
#SBATCH --cpus-per-task=1
#SBATCH --mem=128G
#SBATCH --gpus-per-node=nvidia_h100_80gb_hbm3_1g.10gb:1
#SBATCH --time=01:30:00
#SBATCH --account=rrg-liuqy
#SBATCH --job-name=asi-r2-prof
#SBATCH --output=logs/%x-%j.out
#
# Why does CPU parallel efficiency drop? Three separate measurements, all on
# one 64-core node, in profile_r2/:
#
# 1. Throughput test, no communication at all: K independent single-rank
#    copies of the 20k-element weak-scaling case (ne=33) run at once, pinned
#    one per core and spread over the NUMA domains like mpirun spreads ranks.
#    The slowdown of a copy from K=1 to K is what sharing the node costs
#    (memory bandwidth, shared L3, all-core clock), with no MPI involved.
#    As built, and with FTZ/DAZ preloaded.
# 2. FTZ/DAZ curves: the strong (147k) and weak (20k/rank) series again with
#    libftz.so preloaded, to separate the denormal cost and its load imbalance
#    (only ranks the wave has reached do denormal arithmetic) from the rest.
#    FTZ is a diagnostic here; the solver does not enable it.
# 3. Every xasi run of 2 (and of slurm_cpu.sh) has libmpi_timer.so preloaded:
#    per rank, time inside MPI (halo waits, collectives) vs outside.
#
# Read with rorqual/analyze_profile.py.
set -uo pipefail
exec 2>&1
cd "${SLURM_SUBMIT_DIR}"
export CASES_DIR="$(pwd)/profile_r2"
source rorqual/env.sh
lscpu | grep -E "Model name|Socket|Core|NUMA|MHz"
NSTEP=500

# --- 1. throughput test --------------------------------------------------------
# cores interleaved over the NUMA nodes this job may use: node0 core, node1 core, ...
core_order() {
    local allowed
    allowed=$(taskset -pc $$ | awk -F': ' '{print $2}')
    python3 - "$allowed" <<'PY'
import subprocess, sys
def expand(s):
    out = []
    for part in s.split(","):
        a, _, b = part.partition("-")
        out += range(int(a), int(b or a) + 1)
    return set(out)
allowed = expand(sys.argv[1])
bynode = {}
for line in subprocess.run(["lscpu", "-p=CPU,NODE"], capture_output=True, text=True).stdout.splitlines():
    if line.startswith("#"):
        continue
    cpu, node = map(int, line.split(","))
    if cpu in allowed:
        bynode.setdefault(node, []).append(cpu)
lists = [bynode[n] for n in sorted(bynode)]
order = [l[i] for i in range(max(map(len, lists))) for l in lists if i < len(l)]
print(" ".join(map(str, order)))
PY
}
CORES=($(core_order))
echo "cores in order: ${CORES[*]}"

BASE="$CASES_DIR/tp_base"
prep_base() {   # mesh + database of the ne=33, 1-rank case, kept for the copies
    rm -rf "$BASE"; mkdir -p "$BASE/OUTPUT_FILES"; cd "$BASE" || return 1
    cp -r "$EXAMPLE/DATA" .
    gen_mesh_yaml 33
    set_config 0.05 $NSTEP
    stage mesh mpirun -np 1 "$CPU_BIN/xmesh3D" || return 1
    stage db   mpirun -np 1 "$CPU_BIN/xgen_database" || return 1
    local dt
    dt=$(python3 -c "
import re; m = re.search(r'Recommended Time Step (\S+)', open('run_db.log').read())
print(f'{float(m.group(1)) * 0.05 / 0.0667548:.6g}')") || return 1
    set_config "$dt" $NSTEP
    rm -f OUTPUT_FILES/seismograms_*.h5
    touch "$BASE/db_stamp"
    cd "$SCAL_DIR"
}

throughput() {   # $1 = tag (asbuilt|ftz), $2 = K, $3 = preload ("" for none)
    local tag=$1 k=$2 pre=$3 j dir
    local top="$CASES_DIR/tp_${tag}_k$k"
    rm -rf "$top"; mkdir -p "$top"
    for ((j = 0; j < k; j++)); do
        dir="$top/c$j"; mkdir -p "$dir/OUTPUT_FILES"
        cp -r "$BASE/DATA" "$dir/"
        # the databases are only read: link them, write seismograms locally
        for f in "$BASE"/OUTPUT_FILES/*; do ln -s "$f" "$dir/OUTPUT_FILES/"; done
        (
            cd "$dir" || exit 1
            mpirun -np 1 --bind-to none ${pre:+-x LD_PRELOAD=$pre} \
                taskset -c "${CORES[$j]}" "$CPU_BIN/xasi" > run_asi.log 2>&1
            echo "core ${CORES[$j]} exit $?" > core.txt
        ) &
    done
    wait
    echo "   tp_${tag}_k$k: $(grep -l 'time elapsed' "$top"/c*/run_asi.log | wc -l)/$k finished"
}

echo "== 1. throughput test (independent 1-rank copies, ne=33)"
if prep_base; then
    for k in 1 4 16 32 64; do throughput asbuilt $k ""; done
    for k in 1 4 16 32 64; do throughput ftz $k "$FTZ_LIB"; done
    # the copies must not have written into the shared databases
    find "$BASE/OUTPUT_FILES" -newer "$BASE/db_stamp" -type f | sed 's/^/   MODIFIED: /'
else
    echo "   throughput base FAILED"
fi

# --- 2. FTZ/DAZ scaling curves (+ MPI timer) ------------------------------------
export ASI_PRELOAD="$MPI_TIMER_LIB:$FTZ_LIB"
echo "== 2a. strong scaling with FTZ/DAZ, ne=64 (147k elements)"
for np in 64 32 16 8 4 2 1; do try strong_cpu_ne64_np$np 64 $np cpu $NSTEP; done
echo "== 2b. weak scaling with FTZ/DAZ, ~20k elements per rank"
for pair in 1:33 2:42 4:52 8:66 16:83 32:105 64:132; do
    np=${pair%%:*}; ne=${pair##*:}; try weak_cpu_ne${ne}_np$np $ne $np cpu $NSTEP
done
echo "== done $(date)"
