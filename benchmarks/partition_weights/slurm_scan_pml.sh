#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=192
#SBATCH --cpus-per-task=1
#SBATCH --time=02:00:00
#SBATCH --account=rrg-liuqy
#SBATCH --job-name=pw-scan-pml
#SBATCH --output=logs/%x-%j.out
#
# Weight scan, PML factor, Cartesian PML 5 elements thick, elastic and acoustic separately. 192 ranks (one full node), NE=151 (~1.94M elements),
# 300 steps. See scan_lib.sh.
set -uo pipefail
module use $HOME/.modules
module load fwi/work
export OMP_NUM_THREADS=1 UCX_VFS_ENABLE=n   # UCX vfs thread can segfault at start-up
exec 2>&1
HERE="${SLURM_SUBMIT_DIR}"; cd "$HERE"; source ./scan_lib.sh
export SCAN_CASES="$HERE/scan"
for f in 2.5 3.0 3.5 4.0 4.5 5.5; do scan el cart el_p$f 5 WSEM_W_SOLID=21.5 WSEM_W_PML=$f; done
for f in 2.5 3.0 3.5 4.0 4.5 5.5; do scan ac cart ac_p$f 5 WSEM_W_PML=$f; done
echo "== done"
