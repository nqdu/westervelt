#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=192
#SBATCH --time=00:20:00
#SBATCH --mem=0
#SBATCH --account=rrg-liuqy
#SBATCH --partition=debug
#SBATCH --job-name=wsem-gasi-smoke
#SBATCH --output=%x-%j.out

# Short GASI smoke test: SPECFEM-style central-cube PREM mesh, reference gravity
# from xfwd_grav0, then a few xgasi steps with a force source and two receivers.
set -e
module add fwi/work
export OMP_NUM_THREADS=1
exec 2>&1
ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
RUN=/scratch/nqdu/gasi_smoke
rm -rf "$RUN"; mkdir -p "$RUN/DATA"
cd "$RUN"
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
  solve_tolerance: 1.0e-6
  max_iterations: 2000
  fixed_surface: "fixed_gravity"
  reference_file: "gravity_field_prem_cube"
source:
  format: "ascii"
  filename: "source.in"
  use_external_stf: false
  stf_file: "stf.h5"
receivers:
  format: "ascii"
  filename: "receivers.in"
simulation:
  dt: 0.002
  nstep: 6
  rotation: [0.0, 0.0, 0.0]
  time_scheme: "Newmark"
  stability_check_interval: 10
  print_source_time_func: false
  boundary_conditions: {nt_dump: 5, disabled_bcs: []}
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
2
XX R1 6370.0 0.0 0.0
XX R2 0.0 6370.0 0.0
EOF

echo "-- mesh gen $(date +%T)"
python3 "$ROOT/tools/wsem/global_mesh_cube.py" --out MESH --radius 6371 --core-half-size 566.958 \
    --lateral-elements 6 --cube-material 1 \
    --layers 1221.5:1:2 3480:0:6 6371:1:10 \
    --inf-inner-radius 12742 --inf-outer-factor 2 --vacuum-elements 4
echo "-- xmesh3D $(date +%T)"
mpirun -np 1 "$ROOT/bin/xmesh3D" >/dev/null
echo "-- xgen_database $(date +%T)"
mpirun -np 1 "$ROOT/bin/xgen_database" >/dev/null
rm -f OUTPUT_FILES/grav0.rank*.txt
echo "-- xfwd_grav0 $(date +%T)"
mpirun -np 1 "$ROOT/bin/xfwd_grav0" | tail -3
echo "-- xgasi $(date +%T)"
mpirun -np 1 "$ROOT/bin/xgasi"
echo "GASI SMOKE OK $(date +%T)"
