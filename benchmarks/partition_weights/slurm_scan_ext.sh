#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=192
#SBATCH --cpus-per-task=1
#SBATCH --time=02:00:00
#SBATCH --account=rrg-liuqy
#SBATCH --job-name=pw-scan-ext
#SBATCH --output=logs/%x-%j.out
#
# Weight scan, second round: extend the scans past their edges, repeats, discon at solid 16.
# 300 steps. See scan_lib.sh.
set -uo pipefail
module use $HOME/.modules
module load fwi/work
export OMP_NUM_THREADS=1 UCX_VFS_ENABLE=n   # UCX vfs thread can segfault at start-up
exec 2>&1
HERE="${SLURM_SUBMIT_DIR}"; cd "$HERE"; source ./scan_lib.sh
export SCAN_CASES="$HERE/scan"
for f in 1.5 2.0; do scan el cart el_p$f 5 WSEM_W_SOLID=21.5 WSEM_W_PML=$f; done
scan el cart el_p2.5_rep 5 WSEM_W_SOLID=21.5 WSEM_W_PML=2.5
scan ac cart ac_p5.5 5 WSEM_W_PML=5.5
scan ac cart ac_p3.0_rep 5 WSEM_W_PML=3.0
for f in 2.5 3.0 3.5; do scan el curv el_p$f 5 WSEM_W_SOLID=21.5 WSEM_W_PML=$f; done
scan el curv el_p4.0_rep 5 WSEM_W_SOLID=21.5 WSEM_W_PML=4.0
scan asi cart asi_s12 0 WSEM_W_SOLID=12
for w in 14 16 18; do scan asi cart asi_s${w}_rep 0 WSEM_W_SOLID=$w; done
for f in 1.0 1.18 1.4 1.8; do scan asi cart asi_s16_d$f 0 WSEM_W_SOLID=16 WSEM_W_DISCON=$f; done
echo "== done"
