#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=192
#SBATCH --time=00:30:00
#SBATCH --mem=0
#SBATCH --account=rrg-liuqy
#SBATCH --partition=debug
#SBATCH --job-name=wsem-grav-plot
#SBATCH --output=%x-%j.out

# Regenerate the three resolutions and KEEP each grav0 dump, so the three can be
# overlaid on one figure. The convergence job overwrote OUTPUT_FILES per case.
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
RUN=/scratch/nqdu/grav_plot
CHECK="$ROOT/tools/wsem/check_gravity.py"
PLOT="$ROOT/tools/wsem/plot_gravity.py"

mkdir -p "$RUN/DATA"; cd "$RUN"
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
gen_mesh() {   # $1 = ne, $2..$5 = radial divisions
    python3 "$ROOT/tools/wsem/global_mesh_cube.py" --out MESH --radius 6371 \
        --core-half-size 566.958 --lateral-elements "$1" --cube-material 1 \
        --layers "1221.5:1:$2" "3480:0:$3" "6371:1:$4" \
        --inf-inner-radius 12742 --inf-outer-factor 2 --vacuum-elements "$5" > /dev/null
}

keep_case() {  # $1 = label, $2 = nranks
    mpirun -np "$2" "$ROOT/bin/xmesh3D"       > /dev/null
    mpirun -np "$2" "$ROOT/bin/xgen_database" > /dev/null
    rm -f OUTPUT_FILES/grav0.rank*.txt
    mpirun -np "$2" "$ROOT/bin/xfwd_grav0"    > grav_$1.log
    mkdir -p "case_$1/OUTPUT_FILES" "case_$1/DATA"
    mv OUTPUT_FILES/grav0.rank*.txt "case_$1/OUTPUT_FILES/"
    cp DATA/prem.dat "case_$1/DATA/"
    echo "kept case_$1: $(grep -oE 'no. elemnts in total: [0-9]+' grav_$1.log | head -1)"
}

# Reuse the kept dumps when they are already there; regenerating them is the
# expensive part and they do not change unless the solver does.
if [ -d case_ne12/OUTPUT_FILES ]; then
    echo "=== reusing kept dumps ==="
else
    echo "=== regenerating the three resolutions, keeping every dump ==="
    gen_mesh 6  2 6  10 4 ; keep_case ne6  32
    gen_mesh 9  3 9  15 6 ; keep_case ne9  32
    gen_mesh 12 4 12 20 8 ; keep_case ne12 32
fi

echo "=== plotting ==="
python3 "$ROOT/tools/wsem/plot_gravity_convergence.py" \
    -o "$RUN/gravity_convergence.png" \
    "ne=6:case_ne6" "ne=9:case_ne9" "ne=12:case_ne12"
python3 "$ROOT/tools/wsem/plot_gravity_convergence.py" --dark \
    -o "$RUN/gravity_convergence_dark.png" \
    "ne=6:case_ne6" "ne=9:case_ne9" "ne=12:case_ne12"

echo "figure: $RUN/gravity_convergence.png"
echo "GRAVITY PLOT DONE $(date +%T)"
