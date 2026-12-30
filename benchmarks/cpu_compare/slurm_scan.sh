#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=192
#SBATCH --cpus-per-task=1
#SBATCH --time=01:00:00
#SBATCH --account=rrg-liuqy
#SBATCH --job-name=cpu-scan
#SBATCH --output=logs/%x-%j.out
#
# Weight scan with the new solver: NE=151, 192 ranks, 300 steps, 3 runs per value.
# The weights go into the `partition` section of mesh.yaml, no special build is needed.
#
#   sbatch slurm_scan.sh <new builds> "<el|ac|asi> <cart|curv> <pml thickness> <label> [material]" \
#       'partition: {pml_factor: {solid: @}}' "2 2.5 3"
# @ is replaced by each value in turn. material: iso (default), visco, aniso or anisovisco
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:?}"; source ./lib.sh; cpu_env
export CASES="$CASES/scan"; mkdir -p "$CASES"
NEW=${1:?new builds}; SCAN=${2:?case}; SECTION=${3:?section}; VALUES=${4:?values}
read -r phys geom pml label material <<< "$SCAN"
bin="${NEW}_$geom/bin"
echo "== $SCAN: $SECTION for $VALUES on $(hostname), $(date)"
for v in $VALUES; do
    name="${phys}_${geom}_pml${pml}_${label}_$v"
    prepare "$name" $phys $geom $pml "$bin" "${SECTION//@/$v}" "${material:-iso}" || continue
    for rep in 1 2 3; do solve "$name" new $rep "$bin"; done
    finish "$name"
done
python3 summary.py --cases "$CASES" "${phys}_${geom}_pml${pml}_${label}_"
echo "== done $(date)"
