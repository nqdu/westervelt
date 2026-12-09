#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=192
#SBATCH --cpus-per-task=1
#SBATCH --time=02:00:00
#SBATCH --account=rrg-liuqy
#SBATCH --job-name=pw-scan-asi
#SBATCH --output=logs/%x-%j.out
#
# Weight scan, elastic weight and discon factor, ASI without absorbing layer. 192 ranks (one full node), NE=151 (~1.94M elements),
# 300 steps. See scan_lib.sh.
set -uo pipefail
module use $HOME/.modules
module load fwi/work
export OMP_NUM_THREADS=1 UCX_VFS_ENABLE=n   # UCX vfs thread can segfault at start-up
exec 2>&1
HERE="${SLURM_SUBMIT_DIR}"; cd "$HERE"; source ./scan_lib.sh
export SCAN_CASES="$HERE/scan"
scan asi cart asi_old 0 WSEM_W_SOLID=40 WSEM_W_DISCON=1.2 WSEM_W_DISCON_ALL=1 WSEM_W_DEFAULT=40 WSEM_W_POROUS=60
for w in 14 16 18 20 22 25; do scan asi cart asi_s$w 0 WSEM_W_SOLID=$w; done
for f in 1.0 1.4; do scan asi cart asi_s20_d$f 0 WSEM_W_SOLID=20 WSEM_W_DISCON=$f; done
scan asi cart asi_s20_rep 0 WSEM_W_SOLID=20
echo "== done"
