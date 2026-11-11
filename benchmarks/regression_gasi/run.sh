#!/bin/bash
# GASI regression: the equivalences the coupled loop has to satisfy.
#
# The GASI loop had no validation at all -- only slurm_gasi_smoke.sh, which runs
# 6 steps at -np 1 and checks nothing but the exit code. Two properties are
# cheap to test and between them cover the parts that were wrong:
#
#   A. Omega = 0 and G = 0  =>  GASI == ASI, to round-off.
#      Every gravity term is proportional to g, H, grad(phi) or Omega, all of
#      which are identically zero here, so running with gravity ENABLED must
#      reproduce running with it DISABLED. This is the check .claude/AGENT.md's own
#      validation matrix calls for. It catches a gravity term that is not
#      actually proportional to the reference field -- e.g. the interface kernel
#      used to add +chi_ddot n unconditionally, exactly cancelling the acoustic
#      pressure traction that add_coupling_forces_ac2el supplies.
#
#   B. NP = 1 and NP = 2 agree with gravity ON.
#      The gravity forces are assembled SEM forces, so they have to be added
#      before the MPI exchange; applying them afterwards drops the neighbours'
#      share on shared nodes and is silent at 1 rank.
#
#   NP=<n>    ranks for check B (default 2)
#   BIN=<dir> binaries to use (default $ROOT/bin); point it at build_gpu/bin
#   GPU=1     pass --gpu_mode to the solvers, i.e. run the whole thing on GPU
#
# The GPU run is compared against itself, not against the CPU run: with GPU=1
# both sides of every check are GPU, so check A still means "the gravity terms
# vanish when G = 0" and check C still means "the rank count does not matter".
set -e
NP=${NP:-2}
GPUFLAG=""
if [ "${GPU:-0}" = "1" ]; then GPUFLAG="--gpu_mode"; fi
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
BIN="${BIN:-$ROOT/bin}"
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE"

# $HERE, not $(dirname "$0"): the cd above already moved us, so re-deriving
# the script directory from a RELATIVE $0 would resolve to /lib.sh
source "$HERE/lib.sh"

# mesh.h5/database.h5 store Real-typed arrays, so anything left behind by a
# differently-configured build (WSEM_USE_DOUBLE) would be read back as garbage
rm -rf OUTPUT_FILES out_* MESH

# every file under DATA/ is generated -- config.yaml by gen_config, prem.dat and
# mesh.yaml copied from regression_prem_cube, source.in/receivers.in written
# below -- so the directory itself is not kept in the tree
mkdir -p DATA

cp "$ROOT/benchmarks/regression_prem_cube/DATA/prem.dat" DATA/
cp "$ROOT/benchmarks/regression_prem_cube/DATA/mesh.yaml" DATA/
cat > DATA/source.in <<'EOF'
1
5000.0 0.0 0.0
0.1
 15.0
1.0
1
1.0 0.0 0.0
1
EOF
# within ~200 km of the source at (5000,0,0), so the arrival lands inside the
# simulated window
cat > DATA/receivers.in <<'EOF'
2
XX R1 5200.0 0.0 0.0
XX R2 5000.0 200.0 0.0
EOF

python3 "$ROOT/tools/wsem/global_mesh_cube.py" --out MESH --radius 6371 --core-half-size 566.958 \
    --lateral-elements 6 --cube-material 1 \
    --layers 1221.5:1:2 3480:0:6 6371:1:10 \
    --inf-inner-radius 12742 --inf-outer-factor 2 --vacuum-elements 4 >/dev/null

echo "== A: gravity ON with G=0 vs gravity OFF (both at 1 rank)"
run_case grav0_on  1 true  0.0
run_case grav0_off 1 false 0.0
python3 check_gasi.py out_grav0_on out_grav0_off "Omega=0,G=0: GASI == ASI" 1e-6

# Control for check C: how rank-independent is the purely mechanical solver?
# Assembly and the acoustic/elastic MPI exchanges reorder floating-point sums
# with the partition, so some drift is expected and is NOT a gravity bug. This
# measures it, so check C can be judged against it rather than against zero.
echo "== B: gravity OFF, NP=1 vs NP=$NP (mechanical baseline)"
run_case off1  1     false 0.0
run_case offN  "$NP" false 0.0
python3 check_gasi.py out_off1 out_offN "gravity OFF: NP=1 == NP=$NP" 1e-1

# With gravity on, the rank-to-rank agreement is limited by the REFERENCE field,
# not by the coupled loop. The reference potential phi0 is only converged to the
# CG tolerance, and g = -grad(phi0) amplifies node-scale differences by ~R/h
# (~300 here), so g is reproducible only to tol*300. Measured on this model:
#
#   build   solve_tolerance   phi0 (NP1 vs NP2)   g (NP1 vs NP2)
#   float   1e-6 (floor)      2.2e-06             1.1e-03
#   double  1e-6              4.8e-07             5.8e-05
#   double  1e-11             1.0e-14             2.4e-12
#
# So a float build cannot make g reproducible better than ~1e-3, which is the
# same size as gravity's own share of the signal -- hence the ~6e-3 seismogram
# spread below. It is a precision limit, not an assembly bug: the assembly is
# exact, as the double/1e-11 row shows. Build with WSEM_USE_DOUBLE=ON and a tight
# tolerance for reproducible elasto-gravity runs. The bound here is set to catch
# a real regression in the coupled loop, not to certify reproducibility.
echo "== C: gravity ON, NP=1 vs NP=$NP"
run_case np1  1     true 6.67430e-11
run_case npN  "$NP" true 6.67430e-11
python3 check_gasi.py out_np1 out_npN "gravity ON: NP=1 == NP=$NP" 2e-2

# D. Rotation runs, and is no less rank-consistent than check C.
#
# This is a guard, NOT a validation of the Coriolis physics. Two facts make an
# end-to-end Coriolis check impossible on this model:
#
#   * G = 0 does NOT isolate the Coriolis terms. g = -grad(Phi + Psi) keeps its
#     centrifugal part Psi, which depends on Omega and not on G, so every
#     gravity term stays live. Forcing the issue with a large Omega just makes
#     the centrifugal field unphysical -- Omega = 0.01 rad/s puts it at ~637
#     m/s^2, 65x Earth gravity, and the reference field then dominates the run.
#   * At the real Omega the Coriolis term is ~2 Omega / omega ~ 2e-4 of inertia,
#     an order of magnitude BELOW the 5e-3 rank noise that check C documents for
#     a float build. It cannot be resolved here whatever the tolerance.
#
# The Coriolis kernels are pinned analytically instead, in
# tests/unit_tests/gravity_poisson.cpp: GasiFluid.AuxAccelerationUsesTheCorrectedChiDot
# and AuxAccelerationIncludesTheAuxiliaryVelocity check the node-local
# (I + dt[Omega]x)^-1 (-2 Omega x [grad(chi_dot_{n+1}) + v*]) against the closed
# form, on every node.
echo "== D: rotation on, NP=1 vs NP=$NP (guard: no worse than check C)"
ROT="0.0, 0.0, 7.292e-5"
run_case rot1 1     true 6.67430e-11 "$ROT"
run_case rotN "$NP" true 6.67430e-11 "$ROT"
python3 check_gasi.py out_rot1 out_rotN "rotation on: NP=1 == NP=$NP" 2e-2

echo "regression_gasi: OK"
