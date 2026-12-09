#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=192
#SBATCH --cpus-per-task=1
#SBATCH --time=02:00:00
#SBATCH --account=rrg-liuqy
#SBATCH --job-name=pw-measure2
#SBATCH --output=logs/%x-%j.out
#
# Second pass on the cases prepared by slurm_measure.sh (their databases are
# reused). Every copy timed over steps 50-350, while all 192 run.
#   hom_*   : 192 copies of one configuration (the loaded costs, windowed)
#   mix_*   : two configurations, 96 copies each, interleaved core by core:
#             does an element type cost the same next to another type?
#   asi_pml0 also with perf on 4 copies: coupling cost under load
set -uo pipefail
module use $HOME/.modules
module load fwi/work
export OMP_NUM_THREADS=1
exec 2>&1
HERE="${SLURM_SUBMIT_DIR}"; cd "$HERE"; source ./lib.sh
declare -A BIN=([cart]="$ROOT/bin" [curv]="$ROOT/build_curv/bin")
declare -A SOLVER=([el]=xfwd_el [ac]=xfwd_ac [asi]=xasi)
cfg() { echo "$HERE/cases/$1/$2_pml$3:${BIN[$1]}/${SOLVER[$2]}"; }
summary() { python3 -c "
import statistics as s, sys
for f in sys.argv[1:]:
    x = [float(v) for v in open(f)]
    print(f'   {f.split(\"/cases/\")[1]:40s} n={len(x):3d} mean {s.mean(x)*1e3:8.3f} ms  sd {s.stdev(x)/s.mean(x):5.1%}')" "$@"; }

for build in cart curv; do
    for c in el:0 el:2 el:4 ac:0 ac:2 ac:4 asi:3; do
        p=${c%%:*}; t=${c##*:}
        echo "== hom $build $p pml=$t"
        run_mix hom "$(cfg $build $p $t)"
        summary "$HERE/cases/$build/${p}_pml$t/wtimes_hom.txt"
    done
    echo "== hom $build asi pml=0, perf on 4 copies"
    PERF_CORES="0 48 96 144" run_mix hom "$(cfg $build asi 0)"
    summary "$HERE/cases/$build/asi_pml0/wtimes_hom.txt"
done
for pair in "el 0 ac 0" "el 4 ac 0" "el 0 ac 4" "el 4 ac 4"; do
    set -- $pair
    echo "== mix cart $1 pml=$2 + $3 pml=$4"
    run_mix "mix_$1$2_$3$4" "$(cfg cart $1 $2)" "$(cfg cart $3 $4)"
    summary "$HERE/cases/cart/$1_pml$2/wtimes_mix_$1$2_$3$4.txt" "$HERE/cases/cart/$3_pml$4/wtimes_mix_$1$2_$3$4.txt"
done
echo "== done"
