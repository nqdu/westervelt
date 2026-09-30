#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-node=1
#SBATCH --time=00:20:00
#SBATCH --account=def-liuqy
#SBATCH --partition=debug
#SBATCH --job-name=wsem-grav-gpudbg
#SBATCH --output=%x-%j.out
#
# One-rank diagnostic for the gravity GPU path: a host backtrace from gdb, then
# compute-sanitizer for device-side faults the host trace cannot see.
set -e
module use $HOME/.modules
module load fwi/work cuda
export PATH=$CUDA_HOME/bin:$PATH
export OMP_NUM_THREADS=1
export CUDA_LAUNCH_BLOCKING=1     # make an async kernel fault surface at its launch
exec 2>&1

ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
RUN=/scratch/nqdu/grav_gpudbg
rm -rf "$RUN"; mkdir -p "$RUN"; cd "$RUN"
cp -r "$ROOT/EXAMPLES/global_infinite_gravity/DATA" .
cp "$ROOT/EXAMPLES/global_infinite_gravity"/external_*.dat .
mkdir -p OUTPUT_FILES

"$ROOT/bin/xmesh3D"       > mesh.log
"$ROOT/bin/xgen_database" > db.log

echo "===================== gdb backtrace ====================="
gdb -batch -ex run -ex bt -ex "info registers rip" \
    --args "$ROOT/build_gpu/bin/xfwd_grav0" --gpu_mode 2>&1 | tail -40

echo
echo "===================== compute-sanitizer ====================="
# capture everything: the per-error blocks are what matter and they scroll past
# a tail of the combined stream
compute-sanitizer --tool memcheck --launch-timeout 120 \
    "$ROOT/build_gpu/bin/xfwd_grav0" --gpu_mode > san.log 2>&1 || true
echo "--- error blocks ---"
grep -nE "^========= (Invalid|Program hit|Address|Host Frame|.*kernel|Saved host)" san.log | head -80
echo "--- summary ---"
grep -E "ERROR SUMMARY" san.log
