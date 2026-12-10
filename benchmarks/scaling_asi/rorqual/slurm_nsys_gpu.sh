#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=4
#SBATCH --mem=60G
#SBATCH --gpus-per-node=h100:4
#SBATCH --time=00:20:00
#SBATCH --account=rrg-liuqy
#SBATCH --job-name=asi-r2-nsys
#SBATCH --output=logs/%x-%j.out
#
# Kernel timelines of every rank of trace_r2/trace_gpu_ne128_np4 (databases
# kept by asi-r2-trace-gpu), to see which kernels make rank 2 ~0.6 ms/step
# slower than the others. Only xasi runs again; writes nsys/prof_<rank>.nsys-rep
# in the case directory. Read with: nsys stats -r cuda_gpu_kern_sum ...
set -uo pipefail
exec 2>&1
cd "${SLURM_SUBMIT_DIR}"
export CASES_DIR=$PWD/trace_r2
source rorqual/env.sh
case_dir=$CASES_DIR/trace_gpu_ne128_np4
cd "$case_dir" || exit 1
mkdir -p nsys
mpirun -np 4 --map-by ppr:4:node:PE=4 \
    nsys profile -t cuda,nvtx --stats=false -f true \
        -o "nsys/prof_%q{OMPI_COMM_WORLD_RANK}" \
    "$GPU_BIN/xasi" --gpu_mode > run_nsys.log 2>&1
grep "time elapsed" run_nsys.log
for r in 0 1 2 3; do
    nsys stats -q -r cuda_gpu_kern_sum -f csv -o "nsys/kern_$r" "nsys/prof_$r.nsys-rep" > /dev/null
done
ls -l nsys
echo "== done $(date)"
