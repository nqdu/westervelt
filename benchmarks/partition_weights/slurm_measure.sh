#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=192
#SBATCH --cpus-per-task=1
#SBATCH --time=02:30:00
#SBATCH --account=rrg-liuqy
#SBATCH --job-name=pw-measure
#SBATCH --output=logs/%x-%j.out
#
# Per-element cost of every element type, Cartesian and curvilinear builds.
# See lib.sh. Configurations: el and ac with no absorbing layer and with PML
# 2 and 4 elements thick (two PML fractions, to check the cost model is
# linear), asi with none and with PML 3 (the check of the fitted model), each
# solo and with 192 copies; and perf on solo asi for the coupling cost.
set -uo pipefail
module use $HOME/.modules
module load fwi/work
export OMP_NUM_THREADS=1
exec 2>&1
HERE="${SLURM_SUBMIT_DIR}"; cd "$HERE"; source ./lib.sh
declare -A BIN=([cart]="$ROOT/bin" [curv]="$ROOT/build_curv/bin")
declare -A SOLVER=([el]=xfwd_el [ac]=xfwd_ac [asi]=xasi)

for build in cart curv; do
    for cfg in el:0 el:2 el:4 ac:0 ac:2 ac:4 asi:0 asi:3; do
        phys=${cfg%%:*}; t=${cfg##*:}
        d="$HERE/cases/$build/${phys}_pml$t"
        echo "== $build ${phys} pml=$t"
        prepare "$d" $phys $t "${BIN[$build]}" || { echo "   PREPARE FAILED"; continue; }
        run_copies "$d" "${BIN[$build]}/${SOLVER[$phys]}" 1 solo
        run_copies "$d" "${BIN[$build]}/${SOLVER[$phys]}" 192 loaded
        python3 -c "
import statistics as s
for tag in ('solo', 'loaded'):
    x = [float(v) for v in open('$d/times_' + tag + '.txt')]
    print(f'   {tag:6s} n={len(x):3d} mean {s.mean(x)*1e3:8.3f} ms  min {min(x)*1e3:8.3f}  max {max(x)*1e3:8.3f}')"
    done
    # coupling cost, directly: perf on a solo asi run without absorbing layer
    d="$HERE/cases/$build/asi_pml0"
    mkdir -p "$d/perf_run"; cp -r "$d/DATA" "$d/OUTPUT_FILES" "$d/perf_run/"
    ( cd "$d/perf_run" && taskset -c 0 perf record -F 999 -o ../perf.data -q -- "${BIN[$build]}/xasi" > solve.log 2>&1 )
    rm -rf "$d/perf_run/OUTPUT_FILES"
done
echo "== done"
