#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=192
#SBATCH --cpus-per-task=1
#SBATCH --time=03:00:00
#SBATCH --account=rrg-liuqy
#SBATCH --job-name=pwv-asi_pml0_cart-1n
#SBATCH --output=logs/%x-%j.out
# Validation, asi_pml0_cart, old and new weights, one node. See ../validate_lib.sh.
set -uo pipefail
module use $HOME/.modules
module load fwi/work
export OMP_NUM_THREADS=1 UCX_VFS_ENABLE=n
exec 2>&1
cd "${SLURM_SUBMIT_DIR}"; export VAL_DIR="$PWD"; source ../validate_lib.sh
for w in new old; do
    vrun asi cart $w 0 strong_cpu_ne56_np1 56 1
    vrun asi cart $w 0 strong_cpu_ne56_np192 56 192
    vrun asi cart $w 0 strong_cpu_ne112_np16 112 16
    vrun asi cart $w 0 strong_cpu_ne112_np192 112 192
    vrun asi cart $w 0 weak_cpu_ne151_np192 151 192
done
echo "== done"
