#!/bin/bash
#SBATCH --account=rrg-liuqy
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=1
#SBATCH --mem=24G
#SBATCH --gpus-per-node=nvidia_h100_80gb_hbm3_1g.10gb:1
#SBATCH --time=01:00:00
#SBATCH --job-name=wsem-replay-coupled
#SBATCH --output=%x-%j.out
#
# SIMU_TYPE 'C' of GASI and TASI in both modes, CPU build:
#   sbatch tests/integration_tests/slurm_replay_coupled.sh
module use $HOME/.modules
module load fwi/work cuda
export OMP_NUM_THREADS=1
ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}"
WORKROOT=${WORKROOT:-/lustre10/scratch/$USER/replay_runs}
status=0
for s in gasi tasi; do
    for m in subsample checkpointing; do
        echo "== $s $m"
        if NP=4 bash $ROOT/tests/integration_tests/replay_coupled.sh $s $m $WORKROOT/${s}_$m; then
            echo "== $s $m: OK"
        else
            echo "== $s $m: FAILED"; status=1
        fi
    done
done
[ $status = 0 ] && echo "ALL REPLAYS OK" || echo "SOME REPLAYS FAILED"
exit $status
