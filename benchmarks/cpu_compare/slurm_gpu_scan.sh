#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-node=4
#SBATCH --time=01:15:00
#SBATCH --account=def-liuqy
#SBATCH --job-name=gpu-scan
#SBATCH --output=logs/%x-%j.out
#
# GPU: the device tests, then a short weight scan with 4 ranks on 4 GPUs (submit from
# trig-login). Same case as slurm_scan.sh, on a mesh of NE=112 (0.79M elements).
#   sbatch slurm_gpu_scan.sh <GPU builds>      expects <builds>_cart and <builds>_curv
# or one scan alone, without the tests, with the arguments of slurm_scan.sh:
#   sbatch slurm_gpu_scan.sh <GPU builds> "ac curv 5 pml" 'partition: {pml_factor: @}' "2 3"
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:?}"; source ./lib.sh; cpu_env; module load cuda
GPU=${1:?GPU builds}
export CASES="$CASES/gpu"; mkdir -p "$CASES"
NE=112; NP=4; NSTEP=500; MAP="--map-by ppr:4:node:PE=4"; MPI_TIMER=""; SOLVER_ARGS=--gpu_mode
scan() {   # "<phys> <geom> <pml> <label> [material]" <section with @> <values>
    local phys geom pml label material v name
    read -r phys geom pml label material <<< "$1"
    for v in $3; do
        name="${phys}_${geom}_pml${pml}_${label}_$v"
        prepare "$name" $phys $geom $pml "${GPU}_$geom/bin" "${2//@/$v}" "${material:-iso}" || continue
        for rep in 1 2 3; do solve "$name" gpu $rep "${GPU}_$geom/bin"; done
        finish "$name"
    done
}
if [ $# -gt 1 ]; then
    scan "$2" "$3" "$4"; python3 summary.py --cases "$CASES" "$(echo $2 | awk '{print $1"_"$2"_pml"$3"_"$4"_"}')"; exit
fi
for g in cart curv; do
    (cd "${GPU}_$g" && ctest -L device --output-on-failure > ctest_device.out 2>&1)
    echo "device tests $g: $(grep 'tests passed' "${GPU}_$g/ctest_device.out")"
done
scan "asi cart 0 solid" 'partition: {weights: {solid: @}}' "10 16 22"
for g in cart curv; do for p in el ac; do
    scan "$p $g 5 pml" 'partition: {pml_factor: @}' "1.5 2.5 4 5.5"
done; done
python3 summary.py --cases "$CASES"
echo "== done $(date)"
