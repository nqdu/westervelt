#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=192
#SBATCH --cpus-per-task=1
#SBATCH --time=02:00:00
#SBATCH --account=rrg-liuqy
#SBATCH --job-name=pw-scan-asipml
#SBATCH --output=logs/%x-%j.out
#
# Weight scan, ASI with PML 5 elements thick (solid and fluid PML), single PML factor for the code, elastic weight 16.
# 300 steps. See scan_lib.sh.
set -uo pipefail
module use $HOME/.modules
module load fwi/work
export OMP_NUM_THREADS=1 UCX_VFS_ENABLE=n   # UCX vfs thread can segfault at start-up
exec 2>&1
HERE="${SLURM_SUBMIT_DIR}"; cd "$HERE"; source ./scan_lib.sh
export SCAN_CASES="$HERE/scan"
scan asi cart asipml_old 5 WSEM_W_SOLID=40 WSEM_W_PML=5.5 WSEM_W_DISCON=1.2 WSEM_W_DISCON_ALL=1 WSEM_W_DEFAULT=40 WSEM_W_POROUS=60
for f in 2.0 2.5 3.0; do scan asi cart asipml_p$f 5 WSEM_W_SOLID=16 WSEM_W_PML=$f; done
scan asi curv asipml_old 5 WSEM_W_SOLID=40 WSEM_W_PML=5.5 WSEM_W_DISCON=1.2 WSEM_W_DISCON_ALL=1 WSEM_W_DEFAULT=40 WSEM_W_POROUS=60
for f in 3.5 4.5 5.5 6.5; do scan asi curv asipml_p$f 5 WSEM_W_SOLID=16 WSEM_W_PML=$f; done
echo "== done"
