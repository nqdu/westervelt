#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=192
#SBATCH --cpus-per-task=1
#SBATCH --time=00:45:00
#SBATCH --account=rrg-liuqy
#SBATCH --job-name=cpu-compare
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --array=0-8
#
# Old against new solver, one configuration per array task, always on the same mesh
# and partition (made by the old code):
#   1. check: a small mesh (NE=32), 1500 steps, long enough for the wave to cross the
#      PML; the seismograms of both solvers are compared
#   2. time: NE=151 (1.94M elements), 192 ranks, 300 steps, 3 rounds, old and new taking
#      turns at going first
# With a file of tuned weights, a third variant `tuned` skips the check and runs the new
# solver on a mesh partitioned with them. The file has one line per configuration,
# `<phys>_<geom>_pml<n> partition: {...}`.
#
#   sbatch [--array=...] slurm_compare.sh <old builds> <new builds> [<tuned file> [<NE> <NP>]]
# expects <builds>_cart/bin and <builds>_curv/bin. Arguments, not environment variables:
# sbatch is wrapped with --export=NONE on Trillium.
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:?}"; source ./lib.sh; cpu_env
OLD=${1:?old builds}; NEW=${2:?new builds}; TUNED_FILE=${3:-}
NE=${4:-$NE}; NP=${5:-$NP}
CONFIGS=("el cart 0" "ac cart 0" "asi cart 0" "el cart 5" "ac cart 5" "asi cart 5"
         "el curv 5" "ac curv 5" "asi curv 5")
read -r phys geom pml <<< "${CONFIGS[$SLURM_ARRAY_TASK_ID]}"
old="${OLD}_$geom/bin"; new="${NEW}_$geom/bin"
config="${phys}_${geom}_pml$pml"; name="$config"; TUNED=""
if [ -n "$TUNED_FILE" ]; then
    TUNED=$(sed -n "s/^$config partition:/partition:/p" "$TUNED_FILE")
    [ -n "$TUNED" ] || { echo "no line for $config in $TUNED_FILE"; exit 1; }
    name="${config}_ne${NE}_np${NP}"
fi
echo "== $name on $(hostname), $(date)"

if [ -z "$TUNED" ]; then
    (
        export NE=32 NP=64 NSTEP=1500
        source ./lib.sh
        prepare "check_$name" $phys $geom $pml "$old" && solve "check_$name" old 1 "$old" &&
            solve "check_$name" new 1 "$new" && finish "check_$name"
        python3 compare_seismograms.py "$CASES/check_$name"/out_{old,new}
    )
fi

prepare "$name" $phys $geom $pml "$old" || exit 1
[ -n "$TUNED" ] && { prepare "${name}_tuned" $phys $geom $pml "$new" "$TUNED" || exit 1; }
for rep in 1 2 3; do
    if [ $((rep % 2)) = 1 ]; then
        solve "$name" old $rep "$old"; solve "$name" new $rep "$new"
        [ -n "$TUNED" ] && solve "${name}_tuned" new $rep "$new"
    else
        [ -n "$TUNED" ] && solve "${name}_tuned" new $rep "$new"
        solve "$name" new $rep "$new"; solve "$name" old $rep "$old"
    fi
done
finish "$name"; [ -n "$TUNED" ] && finish "${name}_tuned"
python3 summary.py "$name"
echo "== done $(date)"
