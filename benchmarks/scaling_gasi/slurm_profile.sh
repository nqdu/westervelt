#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=96
#SBATCH --cpus-per-task=1
#SBATCH --gpus-per-node=4
#SBATCH --time=00:40:00   # 4 GPUs x 40 min = 160 GPU-min, under the 180 cap
#SBATCH --account=def-liuqy
#SBATCH --partition=debug
#SBATCH --job-name=gasi-scal-prof
#SBATCH --output=logs/%x-%j.out
#
# Why is xgasi slow on GPU? Three experiments, all at one rank on one H100,
# profiled with nsys (CUDA trace only; no source change, no rebuild):
#
#   1. EXAMPLES/solid_model  -- elastic only, 32^3 elements, no gravity. Says
#      whether the GPU path is slow in general or only where gravity is on.
#   2. xfwd_grav0 on the ne=12 globe -- nothing but the Poisson CG, so the
#      per-kernel table is the cost of one CG iteration.
#   3. xgasi on the same mesh, gravity on and gravity off -- splits a coupled
#      step into its mechanical part and its Poisson solve.
#
# Each GPU run also samples nvidia-smi utilisation: a GPU that is mostly idle
# is waiting on the host, a GPU pinned at 100% is running slow kernels.
set -uo pipefail
module use $HOME/.modules
module load fwi/work cuda
export PATH=$CUDA_HOME/bin:$PATH
export OMP_NUM_THREADS=1
exec 2>&1

cd "${SLURM_SUBMIT_DIR}"
source ./lib.sh
PROF="$SCAL_DIR/profile"
rm -rf "$PROF"
mkdir -p "$PROF"

GPU1=(mpirun -np 1 --map-by ppr:4:node:PE=4)
NSYS=(nsys profile -t cuda --sample=none --cpuctxsw=none --stats=false --force-overwrite=true)

# run a command with a utilisation sampler beside it; $1 = tag
with_util() {
    local tag=$1; shift
    nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits \
        -i 0 -lms 500 > "util_$tag.csv" &
    local smi=$!
    local t0=$SECONDS rc=0
    "$@" > "run_$tag.log" 2>&1 || rc=$?
    kill $smi; wait $smi 2>/dev/null
    echo "   $tag: exit $rc, wall $((SECONDS - t0)) s, mean GPU utilisation" \
         "$(awk -F, '{s+=$1; n++} END {if (n) printf "%.0f%% over %d samples", s/n, n}' "util_$tag.csv")"
    return $rc
}

report() {   # $1 = nsys report file
    for r in cuda_gpu_kern_sum cuda_api_sum cuda_gpu_mem_time_sum; do
        nsys stats --report $r --format csv --output "${1%.nsys-rep}" "$1" > /dev/null 2>&1
    done
    ls "${1%.nsys-rep}"_*.csv
}

timing() { grep -E "average running time|time elapsed|CG iterations" "$1" | sed 's/^/      /'; }

echo "==================== 1. solid_model: elastic, no gravity ===================="
solid() {   # $1 = dir name, $2 = np, $3 = cpu|gpu, $4 = nsys?
    local d="$PROF/$1" np=$2 bin gpuflag="" launch
    mkdir -p "$d/OUTPUT_FILES"; cd "$d"
    cp -r "$ROOT/EXAMPLES/solid_model/DATA" .
    sed -i -e 's/^\(  nstep:\) .*/\1 300/' \
           -e '/^snapshots:/,/^[a-z]/ s/enabled: true/enabled: false/' DATA/config.yaml
    if [ "$3" = gpu ]; then bin="$GPU_BIN"; gpuflag="--gpu_mode"; launch=("${GPU1[@]}")
    else bin="$CPU_BIN"; launch=(mpirun -np "$np" --bind-to core); fi
    "${launch[@]}" "$bin/xmesh3D" > run_mesh.log 2>&1 || { echo "   xmesh3D failed in $d"; tail -5 run_mesh.log; return 1; }
    "${launch[@]}" "$bin/xgen_database" > run_db.log 2>&1 || { echo "   xgen_database failed in $d"; tail -5 run_db.log; return 1; }
    if [ "$3" = gpu ]; then
        with_util el "${launch[@]}" "$bin/xfwd_el" $gpuflag; timing run_el.log
        with_util el_nsys "${launch[@]}" "${NSYS[@]}" -o el "$bin/xfwd_el" $gpuflag && report el.nsys-rep
    else
        "${launch[@]}" "$bin/xfwd_el" > run_el.log 2>&1 || { echo "   xfwd_el failed"; tail -5 run_el.log; return 1; }
        echo "   cpu np=$np:"; timing run_el.log
    fi
    grep -E "no. elemnts in total|total dof" run_el.log | sed 's/^/      /'
}
solid solid_gpu1  1  gpu
solid solid_cpu1  1  cpu
solid solid_cpu16 16 cpu

echo "==================== 2. Poisson CG alone: xfwd_grav0, ne=12 ===================="
globe() {   # $1 = dir name; leaves mesh + database for 1 rank
    local d="$PROF/$1" bin=$2
    mkdir -p "$d/DATA" "$d/OUTPUT_FILES"; cd "$d"
    ln -s "$SCAL_DIR/meshes/ne12" MESH
    cp "$ROOT/benchmarks/regression_prem_cube/DATA/"{prem.dat,mesh.yaml} DATA/
    cp "$ROOT/benchmarks/regression_gasi/DATA/"{source.in,receivers.in} DATA/
    gen_config 0.249996 8
    mpirun -np 1 "$bin/xmesh3D" > run_mesh.log 2>&1 || { echo "   xmesh3D failed"; return 1; }
    mpirun -np 1 "$bin/xgen_database" > run_db.log 2>&1 || { echo "   xgen_database failed"; return 1; }
}
globe globe_gpu1 "$GPU_BIN"
with_util grav0_nsys "${GPU1[@]}" "${NSYS[@]}" -o grav0 "$GPU_BIN/xfwd_grav0" --gpu_mode && report grav0.nsys-rep
timing run_grav0_nsys.log

echo "==================== 3. xgasi, ne=12: gravity on, then off ===================="
with_util gasi_nsys "${GPU1[@]}" "${NSYS[@]}" -o gasi "$GPU_BIN/xgasi" --gpu_mode && report gasi.nsys-rep
timing run_gasi_nsys.log
sed -i 's/^  enabled: true/  enabled: false/' DATA/config.yaml
with_util gasi_nograv "${GPU1[@]}" "$GPU_BIN/xgasi" --gpu_mode
timing run_gasi_nograv.log

echo "==================== CPU, 1 rank, same Poisson solve ===================="
globe globe_cpu1 "$CPU_BIN"
t0=$SECONDS
mpirun -np 1 --bind-to core "$CPU_BIN/xfwd_grav0" > run_grav0.log 2>&1 || echo "   cpu xfwd_grav0 failed"
echo "   cpu xfwd_grav0 np=1: wall $((SECONDS - t0)) s"; timing run_grav0.log
rm -rf "$PROF"/*/OUTPUT_FILES
echo "== done"
