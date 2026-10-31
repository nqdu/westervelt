#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-node=4
#SBATCH --time=00:40:00   # 4 GPUs x 40 min = 160 GPU-min, under the 180 cap
#SBATCH --account=def-liuqy
#SBATCH --partition=debug
#SBATCH --job-name=wsem-point-force
#SBATCH --output=%x-%j.out
#
# SPECFEM3D_GLOBE EXAMPLES/point_force with xgasi on GPU, on SPECFEM's own mesh.
# See EXAMPLES/global_point_force/README.md.
#
#   sbatch benchmarks/slurm_point_force_gpu.sh ["<cases>" [nstep [dyn_tol]]]
#
# sbatch is wrapped with --export=NONE here, so the choices are arguments, with
# the environment variables of the same name as a fallback for running by hand.
#
#   CASES   which runs to do, in order (default "full"):
#             full      gravity + rotation + attenuation, the benchmark itself
#             norot     gravity on, rotation off
#             nograv    gravity and rotation off, same mesh and attenuation
#             elastic   gravity, rotation and attenuation all off
#   NSTEP   time steps (default 1600, the reference's); a short value makes
#           this a pilot that times the step and checks stability
#   DYN_TOL relative tolerance of the per-step potential solve in xgasi
#           (default 1e-6, the same as the reference solve). The reference
#           field is always solved to 1e-6 by xfwd_grav0 first; g is a gradient
#           of it and needs that. The perturbed potential is not differentiated
#           the same way and is a small term, so it can be solved more loosely.
#   NP      MPI ranks = GPUs (default 4)
#
# The mesh is 27-node, so every stage uses the quadratic builds: build_quad/bin
# for the mesher and the database, build_gpu_quad/bin for the solvers. Nothing
# from bin/ or build_gpu/bin may touch this case directory.
#
# Do not run anything else in EXAMPLES/global_point_force while this is queued
# or running: the stages below rewrite DATA/config.yaml and OUTPUT_FILES/.
set -e
module use $HOME/.modules
module load fwi/work cuda
export PATH=$CUDA_HOME/bin:$PATH
export OMP_NUM_THREADS=1
exec 2>&1

ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
CPU_BIN="$ROOT/build_quad/bin"
GPU_BIN="$ROOT/build_gpu_quad/bin"
CASES="${1:-${CASES:-full}}"
NSTEP="${2:-${NSTEP:-1600}}"
DYN_TOL="${3:-${DYN_TOL:-1.0e-6}}"
NP="${NP:-4}"

cd "$ROOT/EXAMPLES/global_point_force"
mkdir -p OUTPUT_FILES logs

# Run one stage with its output in a log file. A stage that fails prints the
# end of its log and stops the job: piping a solver into tail hides its exit
# status, and the next stage then runs happily on stale files.
stage() {   # $1 = log name, rest = command
    local log="logs/$1.log"; shift
    local t0=$SECONDS
    if ! "$@" > "$log" 2>&1; then
        echo "FAILED: $*"
        echo "--- last 40 lines of $log ---"
        tail -n 40 "$log"
        exit 1
    fi
    echo "   ok ($((SECONDS - t0)) s): $*"
}

for case in $CASES; do
    echo "===================== case: $case, $NSTEP steps, $NP ranks ====================="
    case "$case" in
        full)    flags="" ;;
        norot)   flags="--no-rotation" ;;
        nograv)  flags="--no-gravity --no-rotation" ;;
        elastic) flags="--no-gravity --no-rotation --no-attenuation" ;;
        *) echo "unknown case $case"; exit 1 ;;
    esac
    python3 prepare.py --nstep "$NSTEP" $flags

    # stale results must not survive into this case's comparison
    rm -f OUTPUT_FILES/seismograms_*.h5 OUTPUT_FILES/grav0.rank*.txt

    stage "${case}_mesh" mpirun -np "$NP" "$CPU_BIN/xmesh3D"
    stage "${case}_db"   mpirun -np "$NP" "$CPU_BIN/xgen_database"
    grep -E "Recommended Time Step|Maximum Frequency" "logs/${case}_db.log" || true

    if [ "$case" = "full" ] || [ "$case" = "norot" ]; then
        stage "${case}_grav0" mpirun -np "$NP" "$GPU_BIN/xfwd_grav0" --gpu_mode
        grep -E "CG iterations|converged|WARNING" "logs/${case}_grav0.log" || true
        # informational: the reference field against the analytic g(r) of the
        # same profile. Its verdict does not stop the run.
        if PROFILE=DATA/iasp91.dat R_IN=12742 \
               python3 "$ROOT/tools/wsem/check_gravity.py" > "logs/${case}_check_gravity.log" 2>&1; then
            echo "   reference gravity check passed"
        else
            echo "   reference gravity check DID NOT PASS"
        fi
        grep -E "radial error|tangential|exterior|gravity_reference_check|p0" \
            "logs/${case}_check_gravity.log" || tail -n 5 "logs/${case}_check_gravity.log"
    fi

    if [ "$case" = "full" ] || [ "$case" = "norot" ]; then
        # same deck, only gravity.solve_tolerance differs from the reference stage
        python3 prepare.py --nstep "$NSTEP" $flags --solve-tolerance "$DYN_TOL"
    fi
    stage "${case}_gasi" mpirun -np "$NP" "$GPU_BIN/xgasi" --gpu_mode
    grep -E "CFL|average running time|max norm displacement|time elapsed" \
        "logs/${case}_gasi.log" | tail -n 12

    mkdir -p "out_${case}"
    rm -f "out_${case}"/*.h5
    cp OUTPUT_FILES/seismograms_*.h5 "out_${case}/"
    cp DATA/config.yaml "out_${case}/config.yaml"
    echo "   seismograms saved to out_${case}/"
done

echo "slurm_point_force_gpu: done"
