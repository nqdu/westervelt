#!/bin/bash
#SBATCH --account=rrg-liuqy
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
#SBATCH --gpus-per-node=nvidia_h100_80gb_hbm3_1g.10gb:1
#SBATCH --time=03:00:00
#SBATCH --job-name=wsem-adj-fd-cpu
#SBATCH --output=%x-%j.out
#
# Adjoint finite-difference tests with the CPU build (bin/):
#   sbatch tests/adjoint_fd/slurm_cpu.sh ["<runs>"]
# a run is <case>[:<save_state>[:<scheme>[:boundary]]], default the list below.
module use $HOME/.modules
module load fwi/work cuda
export OMP_NUM_THREADS=1
ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}"
WORKROOT=${WORKROOT:-/lustre10/scratch/$USER/adjoint_fd_runs}
RUNS=${1:-"elastic:checkpointing elastic_receiver:checkpointing elastic_att:checkpointing elastic_scaled:checkpointing elastic:checkpointing:RK elastic:backward elastic:subsample acoustic:checkpointing acoustic_receiver:checkpointing acoustic_att:checkpointing asi:checkpointing:Newmark:boundary"}

status=0
for run in $RUNS; do
    IFS=: read -r c st sc bd <<< "$run"
    st=${st:-checkpointing}; sc=${sc:-Newmark}
    b=0; [ "$bd" = "boundary" ] && b=1
    # backward rebuilds the forward field with an error that the singular adjoint
    # field multiplies at the receivers; subsample aliases the near-Nyquist part of
    # the adjoint acceleration. Both are approximations, checked more loosely.
    tol=0.05; [ "$st" = backward ] && tol=0.15; [ "$st" = subsample ] && tol=0.3
    TOL=$tol SAVE_STATE=$st SCHEME=$sc BOUNDARY=$b NP=4 BIN=$ROOT/bin \
        bash $ROOT/tests/adjoint_fd/run.sh $c $WORKROOT/cpu_${c}_${st}_${sc} || status=1
done

# backward rebuilds the same forward field as checkpointing: same kernels outside the
# PML, up to its reconstruction error (volume-weighted L1, see fd_tools.py diffkl)
K=$WORKROOT
if [ -f $K/cpu_elastic_backward_Newmark/KL/frechet_l2.h5 ] && [ -f $K/cpu_elastic_checkpointing_Newmark/KL/frechet_l2.h5 ]; then
    echo "== backward vs checkpointing"
    python3 $ROOT/tests/adjoint_fd/fd_tools.py diffkl --tol 0.05 --mesh $K/cpu_elastic_checkpointing_Newmark/OUTPUT_FILES/mesh.h5 \
        $K/cpu_elastic_checkpointing_Newmark/KL/frechet_l2.h5 $K/cpu_elastic_backward_Newmark/KL/frechet_l2.h5 || status=1
fi
[ $status = 0 ] && echo "ALL CPU RUNS OK" || echo "SOME CPU RUNS FAILED"
exit $status
