#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=192
#SBATCH --time=01:00:00
#SBATCH --mem=0
#SBATCH --account=rrg-liuqy
#SBATCH --partition=debug
#SBATCH --job-name=wsem-grav-conv
#SBATCH --output=%x-%j.out

# Reference-gravity resolution and rank study.
#
# Two questions, one job:
#
#   A. Does the solution converge as the mesh is refined? The mesh is refined
#      uniformly -- laterally AND radially together -- so the errors below are a
#      genuine convergence sequence rather than a change of aspect ratio.
#
#   B. Is the answer still independent of the rank count on a big mesh? The CG
#      trajectory depends on the order of the MPI reductions, which is what made
#      the old solver converge at 2 ranks and diverge at 4, so rank count is a
#      real axis of the test matrix and not a formality.
#
# Everything runs from one mesh generation per resolution; the pipeline is
# xmesh3D -> xgen_database -> xfwd_grav0 -> check_gravity.py.
set -e
module add fwi/work
export OMP_NUM_THREADS=1
exec 2>&1

ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
RUN=/scratch/nqdu/grav_conv
CHECK="$ROOT/tools/wsem/check_gravity.py"
PLOT="$ROOT/tools/wsem/plot_gravity.py"

rm -rf "$RUN"; mkdir -p "$RUN/DATA"; cd "$RUN"
cp "$ROOT/benchmarks/regression_prem_cube/DATA/prem.dat" DATA/
cp "$ROOT/benchmarks/regression_prem_cube/DATA/mesh.yaml" DATA/

cat > DATA/config.yaml <<'YAML'
materials:
  domain:
    - {tag: 0, fileorstr: "prem.dat", type: "1d"}
    - {tag: 1, fileorstr: "prem.dat", type: "1d"}
    - {tag: 2, type: "gravity"}
  pml: {f0: 0.3, order: 2, k0: 1.0, k1: 0.0}
  sponge: {f0: 0.4, order: 2}
  attenuation: {freq_ref: 1.}
scaling: {density: 1., modulus: 1., force: 1.0, G: 6.67430e-11}
gravity:
  enabled: true
  solve_tolerance: 1.0e-8
  max_iterations: -1
  fixed_surface: "fixed_gravity"
  reference_file: "gravity_field_conv"
source: {format: "ascii", filename: "source.in", use_external_stf: false, stf_file: "stf.h5"}
receivers: {format: "ascii", filename: "receivers.in"}
simulation:
  dt: 0.5
  nstep: 1
  rotation: [0.0, 0.0, 0.0]
  time_scheme: "Newmark"
  stability_check_interval: 100
  print_source_time_func: false
  boundary_conditions: {nt_dump: 50, disabled_bcs: []}
seismograms:
  format: "h5"
  nt_chunk: 0
  fields: {displacement: false, velocity: false, acceleration: false, strain: false, pressure: false}
snapshots: {enabled: false, save_type: "h5", interval: 50, high_resolution: false, fields: ["displ_norm"]}
adjoint: {save_state: {type: "none", points_per_period: 8, kernel_f0: 5.0, nt_dump: 10}, adj_sources: {filename: "adj_sources.h5"}}
green_db: {enabled: false, type: "strain"}
YAML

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
cat > DATA/receivers.in <<'EOF'
1
XX R1 5200.0 0.0 0.0
EOF

# ---------------------------------------------------------------- helpers ----
gen_mesh() {   # $1 = ne, $2 = inner-core nz, $3 = outer-core nz, $4 = mantle nz, $5 = vacuum nz
    python3 "$ROOT/tools/wsem/global_mesh_cube.py" --out MESH --radius 6371 \
        --core-half-size 566.958 --lateral-elements "$1" --cube-material 1 \
        --layers "1221.5:1:$2" "3480:0:$3" "6371:1:$4" \
        --inf-inner-radius 12742 --inf-outer-factor 2 --vacuum-elements "$5"
}

run_case() {   # $1 = label, $2 = nranks
    local t0=$SECONDS
    mpirun -np "$2" "$ROOT/bin/xmesh3D"       > mesh_$1.log
    mpirun -np "$2" "$ROOT/bin/xgen_database" > db_$1.log
    rm -f OUTPUT_FILES/grav0.rank*.txt
    mpirun -np "$2" "$ROOT/bin/xfwd_grav0"    > grav_$1.log
    local dt=$((SECONDS - t0))

    local nel ndof it halo
    # the element/dof totals are printed by the mesh READER, so they land in the
    # solver log rather than the mesher's
    nel=$(grep -oE 'no. elemnts in total: [0-9]+' grav_$1.log | grep -oE '[0-9]+$' | head -1)
    ndof=$(grep -oE 'total dof: NDof = [0-9]+' grav_$1.log | grep -oE '[0-9]+$' | head -1)
    halo=$(grep -c 'halo consistency: OK' mesh_$1.log || true)
    it=$(grep -oE 'CG iterations = [0-9]+' grav_$1.log | grep -oE '[0-9]+' | tr '\n' '/' | sed 's#/$##')

    echo "-- checking $1 ($2 ranks, ${dt}s) --"
    python3 "$CHECK" > check_$1.log 2>&1 || true
    local gp50 gp90 gmax pp50 pmax ok
    # "radial error / g(b)   [p50 p90 p99 max] = v1 v2 v3 v4" -> values are $10..$13
    gp50=$(grep 'radial error' check_$1.log | awk '{print $10}')
    gp90=$(grep 'radial error' check_$1.log | awk '{print $11}')
    gmax=$(grep 'radial error' check_$1.log | awk '{print $13}')
    pp50=$(grep 'p0 error'     check_$1.log | awk '{print $10}')
    pmax=$(grep 'p0 error'     check_$1.log | awk '{print $13}')
    ok=$(tail -1 check_$1.log)

    printf '%-12s %5s %9s %10s %12s %10s %10s %10s %10s %10s  %s\n' \
        "$1" "$2" "$nel" "$ndof" "$it" "$gp50" "$gp90" "$gmax" "$pp50" "$pmax" "$ok" \
        >> results.txt
    echo "   halo-consistency lines: $halo"
}

header() {
    printf '%-12s %5s %9s %10s %12s %10s %10s %10s %10s %10s  %s\n' \
        case ranks elements dof "CG phi/p0" "g p50" "g p90" "g max" "p0 p50" "p0 max" verdict >> results.txt
}

# ------------------------------------------------------------------ study ----
: > results.txt
header

echo "===================== A. resolution (32 ranks) ====================="
echo "--- L1: ne=6 ---";  gen_mesh 6  2 6  10 4 ; run_case L1_ne6  32
echo "--- L2: ne=9 ---";  gen_mesh 9  3 9  15 6 ; run_case L2_ne9  32
echo "--- L3: ne=12 ---"; gen_mesh 12 4 12 20 8 ; run_case L3_ne12 32

echo "" >> results.txt
echo "===================== B. rank independence (ne=9) ====================="
gen_mesh 9 3 9 15 6
for NP in 8 16 32 64; do
    echo "--- ne=9 at NP=$NP ---"
    run_case "R_np${NP}" "$NP"
done

# figure from the finest mesh
echo "===================== figure (ne=12) ====================="
gen_mesh 12 4 12 20 8
mpirun -np 32 "$ROOT/bin/xmesh3D"       > /dev/null
mpirun -np 32 "$ROOT/bin/xgen_database" > /dev/null
rm -f OUTPUT_FILES/grav0.rank*.txt
mpirun -np 32 "$ROOT/bin/xfwd_grav0"    > grav_fig.log
python3 "$PLOT" -o "$RUN/gravity_check_ne12.png"
python3 "$CHECK" | tail -8

echo ""
echo "======================== SUMMARY ========================"
cat results.txt
echo "========================================================="
echo "figure: $RUN/gravity_check_ne12.png"
echo "GRAVITY CONVERGENCE DONE $(date +%T)"
