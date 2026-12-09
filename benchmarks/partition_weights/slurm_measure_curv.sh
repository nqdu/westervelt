#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=192
#SBATCH --cpus-per-task=1
#SBATCH --time=02:00:00
#SBATCH --account=rrg-liuqy
#SBATCH --job-name=pw-measure-curv
#SBATCH --output=logs/%x-%j.out
#
# Curvilinear build, redone with the full workflow (xcube2sph, xtrans_src_rec):
# the first curvilinear measurements skipped them and their PML fields diverged
# (kept in cases_bad/). Same configurations as slurm_measure.sh, solo and 192
# copies timed over steps 50-350 (slurm_measure2.sh), perf on asi without PML.
set -uo pipefail
module use $HOME/.modules
module load fwi/work
export OMP_NUM_THREADS=1 UCX_VFS_ENABLE=n
exec 2>&1
HERE="${SLURM_SUBMIT_DIR}"; cd "$HERE"; source ./lib.sh
B="$ROOT/build_curv/bin"
declare -A SOLVER=([el]=xfwd_el [ac]=xfwd_ac [asi]=xasi)
for c in el:0 el:2 el:4 ac:0 ac:2 ac:4 asi:0 asi:3; do
    p=${c%%:*}; t=${c##*:}; d="$HERE/cases/curv/${p}_pml$t"
    echo "== curv $p pml=$t"
    prepare "$d" $p $t "$B" || { echo "   PREPARE FAILED"; continue; }
    run_copies "$d" "$B/${SOLVER[$p]}" 1 solo
    if [ $c = asi:0 ]; then PERF_CORES="0 48 96 144" run_mix hom "$d:$B/${SOLVER[$p]}"
    else run_mix hom "$d:$B/${SOLVER[$p]}"; fi
    python3 -c "
import statistics as s
x = [float(v) for v in open('$d/wtimes_hom.txt')]; y = float(open('$d/times_solo.txt').read())
print(f'   solo {y*1e3:8.3f} ms   192 copies {s.mean(x)*1e3:8.3f} ms (sd {s.stdev(x)/s.mean(x):.1%}, n={len(x)})')"
    echo "   max norm (solo): $(grep 'max norm' $d/solve_solo.log | tail -2 | sed 's/.*= //' | tr '\n' ' ')"
done
echo "== done"
