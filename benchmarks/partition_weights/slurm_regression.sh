#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=192
#SBATCH --cpus-per-task=1
#SBATCH --time=01:00:00
#SBATCH --account=rrg-liuqy
#SBATCH --partition=debug
#SBATCH --job-name=pw-regression
#SBATCH --output=logs/%x-%j.out
# The repository's regression checks with the new partition weights (bin/).
set -uo pipefail
module use $HOME/.modules
module load fwi/work
export OMP_NUM_THREADS=1 UCX_VFS_ENABLE=n
exec 2>&1
B="$(cd "${SLURM_SUBMIT_DIR}/.." && pwd)"
for r in regression_fluid regression_prem_cube regression_gasi; do
    echo "######## $r"
    ( cd "$B/$r" && bash run.sh ) > "${SLURM_SUBMIT_DIR}/logs/$r.log" 2>&1
    echo "exit $?"; grep -E "OK|PASS|FAIL|mismatch|Error|error" "${SLURM_SUBMIT_DIR}/logs/$r.log" | tail -8
done
echo "== done"
