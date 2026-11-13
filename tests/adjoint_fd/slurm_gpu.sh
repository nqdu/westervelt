#!/bin/bash
#SBATCH --account=rrg-liuqy
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --gpus-per-node=h100:1
#SBATCH --time=01:00:00
#SBATCH --job-name=wsem-adj-fd-gpu
#SBATCH --output=%x-%j.out
#
# Adjoint finite-difference tests with the GPU build (build_gpu/bin), four ranks on
# one GPU (the same partitioning as slurm_cpu.sh, so the kernels compare entry by entry):   sbatch tests/adjoint_fd/slurm_gpu.sh ["<runs>"]
module use $HOME/.modules
module load fwi/work cuda
export OMP_NUM_THREADS=1
ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}"
WORKROOT=${WORKROOT:-/lustre10/scratch/$USER/adjoint_fd_runs}
RUNS=${1:-"elastic:checkpointing asi:checkpointing:Newmark:boundary acoustic:checkpointing elastic_att:checkpointing acoustic_att:checkpointing"}

status=0
for run in $RUNS; do
    IFS=: read -r c st sc bd <<< "$run"
    st=${st:-checkpointing}; sc=${sc:-Newmark}
    b=0; [ "$bd" = "boundary" ] && b=1
    GPU=1 SAVE_STATE=$st SCHEME=$sc BOUNDARY=$b NP=4 BIN=$ROOT/build_gpu/bin \
        bash $ROOT/tests/adjoint_fd/run.sh $c $WORKROOT/gpu_${c}_${st}_${sc} || status=1
done

# the GPU kernels against the CPU ones of the same case, when both exist
for c in elastic asi acoustic elastic_att acoustic_att; do
    a=$WORKROOT/cpu_${c}_checkpointing_Newmark/KL/frechet_l2.h5
    g=$WORKROOT/gpu_${c}_checkpointing_Newmark/KL/frechet_l2.h5
    if [ -f $a ] && [ -f $g ]; then
        echo "== $c: GPU vs CPU kernels"
        # hess (int a.a dt) collects the near-Nyquist noise of the adjoint acceleration,
        # which the two builds round differently; it is a preconditioner, not compared
        python3 $ROOT/tests/adjoint_fd/fd_tools.py diffkl --tol 1e-2 --skip hess \
            --mesh $WORKROOT/cpu_${c}_checkpointing_Newmark/OUTPUT_FILES/mesh.h5 $a $g || status=1
    fi
done
[ $status = 0 ] && echo "ALL GPU RUNS OK" || echo "SOME GPU RUNS FAILED"
exit $status
