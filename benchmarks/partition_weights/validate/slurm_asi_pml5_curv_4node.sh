#!/bin/bash
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=192
#SBATCH --cpus-per-task=1
#SBATCH --time=02:00:00
#SBATCH --account=rrg-liuqy
#SBATCH --job-name=pwv-asi_pml5_curv-4n
#SBATCH --output=logs/%x-%j.out
# Validation, asi_pml5_curv, old and new weights, 2 and 4 full nodes. See ../validate_lib.sh.
set -uo pipefail
module use $HOME/.modules
module load fwi/work
export OMP_NUM_THREADS=1 UCX_VFS_ENABLE=n
exec 2>&1
cd "${SLURM_SUBMIT_DIR}"; export VAL_DIR="$PWD"; source ../validate_lib.sh
for w in new old; do
    vrun asi curv $w 5 strong_cpu_ne56_np384 56 384
    vrun asi curv $w 5 strong_cpu_ne112_np384 112 384
    vrun asi curv $w 5 strong_cpu_ne112_np768 112 768
    vrun asi curv $w 5 weak_cpu_ne189_np384 189 384
    vrun asi curv $w 5 weak_cpu_ne239_np768 239 768
done
echo "== done"
