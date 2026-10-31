#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-node=4   # the debug partition allocates whole nodes
#SBATCH --time=00:20:00     # 4 GPUs x 20 min = 80 GPU-min, under the 180 cap
#SBATCH --account=def-liuqy
#SBATCH --partition=debug
#SBATCH --job-name=wsem-tasi-gpu
#SBATCH --output=%x-%j.out
#
# TASI on GPU. The thermoelastic coupling kernels of src/kernels/gpu/thermoelastic.cu
# are new, and until they existed xtasi refused to start under --gpu_mode at all
# (the guard in solver/TASI/init.cpp) precisely because a missing coupling term
# would have left a GPU run quietly solving the UNCOUPLED problem.
#
# So the point of this job is not only "does it run":
#
#   1. unit_thermoelastic -- on a real device, the CPU-vs-GPU comparison of all
#      six operators. On a GPU-less machine those cases GTEST_SKIP, so this is
#      the only place they actually execute.
#   2. full ctest on the GPU build.
#   3. EXAMPLES/thermoelastic on CPU and on GPU, seismograms compared. The
#      example's whole signal IS the thermoelastic coupling -- a heat pulse
#      pushing the solid outwards -- so agreement with the CPU run is a direct
#      check that the coupling is present on the device, which is exactly what
#      the old guard existed to protect.
#   4. EXAMPLES/thermo_acoustic_solid, the same way. That deck is solid+fluid+heat, so it
#      is the one that reaches the other four kernels -- the fluid-volume pair
#      and the two interface operators -- end to end, including the halo
#      exchange that carries the batch-0 interface contribution at NP>1.
#
# Coverage: step 3 reaches the two SOLID operators, step 4 the remaining four.
# Together with step 1 at kernel level, that is all six on a real device.
set -euo pipefail   # pipefail: a solver piped into `tail` would otherwise report
                    # tail's status, so a crash would sail past set -e and the
                    # comparison would run on the PREVIOUS run's seismograms.
module use $HOME/.modules
module load fwi/work cuda
export PATH=$CUDA_HOME/bin:$PATH
export OMP_NUM_THREADS=1
exec 2>&1

ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
CASE="$ROOT/EXAMPLES/thermoelastic"
CPU_BIN="$ROOT/bin"              # the CPU tree installs into the repo-root bin/
GPU_BIN="$ROOT/build_gpu/bin"
NP=${NP:-4}   # NP>1 also exercises the halo exchange of the coupling terms

echo "===================== 1. thermoelastic kernels, CPU vs GPU ====================="
# --gtest_brief=0 so the SKIPs are visible if the device is somehow absent
"$ROOT/build_gpu/tests/unit_thermoelastic" --gtest_filter='ThermoelasticKernelGpu.*'

echo
echo "===================== 2. ctest on the GPU build ====================="
(cd "$ROOT/build_gpu" && ctest --output-on-failure | tail -n 12)

echo
echo "===================== 3. EXAMPLES/thermoelastic, CPU vs GPU ====================="
cd "$CASE"
mkdir -p OUTPUT_FILES

run_solver () {
    local label="$1"; shift
    # Delete the previous run's seismograms first: a solver that fails to launch
    # would otherwise leave them in place and the comparison would "pass".
    rm -f OUTPUT_FILES/seismograms_*.h5
    echo "--- $label ---"
    local log="OUTPUT_FILES/run_${label}.log"
    time mpirun -np $NP "$@" > "$log" 2>&1
    tail -n 8 "$log"
    # return, not exit: the GPU call below is used as an `if` condition, where the
    # caller decides what a failure means. The CPU call is not, so `set -e` still
    # aborts the job there.
    ls OUTPUT_FILES/seismograms_*.h5 >/dev/null 2>&1 || {
        echo "$label: no seismograms were written"; return 1; }
}

mpirun -np $NP "$CPU_BIN/xmesh3D"       | tail -n 5
mpirun -np $NP "$CPU_BIN/xgen_database" | tail -n 5

run_solver cpu "$CPU_BIN/xtasi"
rm -rf OUTPUT_FILES_CPU && mkdir -p OUTPUT_FILES_CPU
cp OUTPUT_FILES/seismograms_*.h5 OUTPUT_FILES_CPU/

run_solver gpu "$GPU_BIN/xtasi" --gpu_mode

echo
echo "--- CPU vs GPU ---"
# One field at a time. check_gasi.py normalises by a single peak over everything
# it loads, and here the temperature is O(1e2) while the displacement is O(1e-6):
# comparing them together would normalise the displacement by the temperature
# and pass for free. The displacement is the half that carries the coupling.
#
# 1e-3 of peak: 40 implicit steps in a float build, so the two runs differ by
# round-off accumulated through the Krylov solve, not by nothing.
CHK="$ROOT/benchmarks/regression_gasi/check_gasi.py"
python3 "$CHK" OUTPUT_FILES_CPU OUTPUT_FILES "displacement" 1e-3 "seismograms_el.h5"
python3 "$CHK" OUTPUT_FILES_CPU OUTPUT_FILES "temperature"  1e-3 "seismograms_heat.h5"

echo
echo "===================== 4. EXAMPLES/thermo_acoustic_solid, CPU vs GPU ====================="
# The solid+fluid+heat deck: this is the one that exercises the fluid-volume and
# interface coupling kernels end to end. Its own benchmark.py checks the physics
# on the CPU; what this step adds is that the DEVICE reproduces it.
cd "$ROOT/EXAMPLES/thermo_acoustic_solid"
mkdir -p OUTPUT_FILES

mpirun -np $NP "$CPU_BIN/xmesh3D"       | tail -n 5
mpirun -np $NP "$CPU_BIN/xgen_database" | tail -n 5

run_solver cpu "$CPU_BIN/xtasi"
rm -rf OUTPUT_FILES_CPU && mkdir -p OUTPUT_FILES_CPU
cp OUTPUT_FILES/seismograms_*.h5 OUTPUT_FILES_CPU/

run_solver gpu "$GPU_BIN/xtasi" --gpu_mode

echo
echo "--- CPU vs GPU ---"
# One file at a time, for the reason in check_gasi.py's docstring: the
# temperature is O(1e2) and the displacement O(1e-6), so comparing them together
# would normalise the displacement by the temperature and pass for free.
#
# The acoustic file is the point of this step. Its pressure channel is chi'', the
# least smooth quantity in the system and the one that amplifies a round-off
# perturbation fastest, so it gets the looser bound -- see the CPU-vs-GPU section
# of EXAMPLES/typhoon_cart/README.md for the same effect measured over time.
python3 "$CHK" OUTPUT_FILES_CPU OUTPUT_FILES "tas displacement"   1e-3 "seismograms_el.h5"
python3 "$CHK" OUTPUT_FILES_CPU OUTPUT_FILES "tas fluid"          5e-3 "seismograms_ac.h5"
python3 "$CHK" OUTPUT_FILES_CPU OUTPUT_FILES "tas temperature"    1e-3 "seismograms_heat.h5"

echo
echo "DONE"
