#!/bin/bash
# Shared harness for the GASI regression. Sourced by run.sh and by the slurm
# validation jobs, which need to drive the same cases with a different set of
# binaries (build_gpu/bin) without re-running the whole check list.
#
# Callers set, before sourcing or before calling run_case:
#   BIN       directory holding the solver binaries
#   GPUFLAG   "--gpu_mode" to run on GPU, empty for CPU

gen_config() {   # $1 = gravity enabled, $2 = G, $3 = rotation vector
cat > DATA/config.yaml <<YAML
materials:
  domain:
    - {tag: 0, fileorstr: "prem.dat", type: "1d"}
    - {tag: 1, fileorstr: "prem.dat", type: "1d"}
    - {tag: 2, type: "gravity"}
  pml: {f0: 0.3, order: 2, k0: 1.0, k1: 0.0}
  sponge: {f0: 0.4, order: 2}
  attenuation: {freq_ref: 1.}
scaling: {density: 1., modulus: 1., force: 1.0, G: $2}
gravity:
  enabled: $1
  solve_tolerance: 1.0e-6
  max_iterations: 2000
  fixed_surface: "fixed_gravity"
  reference_file: "gravity_field_gasi"
source: {format: "ascii", filename: "source.in", use_external_stf: false, stf_file: "stf.h5"}
receivers: {format: "ascii", filename: "receivers.in"}
simulation:
  # The mesher recommends dt ~ 0.75 at CFL 0.5. 60 steps of 0.5 s = 30 s, which
  # is long enough for the P wave to cross the 200 km from the source to the
  # receivers below; at the smoke test's dt = 0.002 the traces are still pure
  # round-off noise when the run ends, and comparing them means nothing.
  dt: 0.5
  nstep: 60
  rotation: [$3]
  time_scheme: "Newmark"
  stability_check_interval: 100
  print_source_time_func: false
  boundary_conditions: {nt_dump: 50, disabled_bcs: []}
seismograms:
  format: "h5"
  nt_chunk: 0
  fields: {displacement: true, velocity: false, acceleration: false, strain: false, pressure: true}
snapshots: {enabled: false, save_type: "h5", interval: 50, high_resolution: false, fields: ["displ_norm"]}
adjoint: {save_state: {type: "none", points_per_period: 8, kernel_f0: 5.0, nt_dump: 10}, adj_sources: {filename: "adj_sources.h5"}}
green_db: {enabled: false, type: "strain"}
YAML
}

run_case() {   # $1 = label, $2 = nranks, $3 = gravity enabled, $4 = G,
               # $5 = rotation vector (default no rotation)
    gen_config "$3" "$4" "${5:-0.0, 0.0, 0.0}"
    # keep the logs: a solver that aborts prints its reason on stdout, and
    # discarding it turns a diagnosable failure into a bare exit code
    mpirun -np "$2" "$BIN/xmesh3D"       > "run_$1_mesh.log"
    mpirun -np "$2" "$BIN/xgen_database" > "run_$1_db.log"
    if [ "$3" = "true" ]; then
        rm -f OUTPUT_FILES/grav0.rank*.txt
        mpirun -np "$2" "$BIN/xfwd_grav0" $GPUFLAG > "run_$1_grav0.log"
    fi
    if ! mpirun -np "$2" "$BIN/xgasi" $GPUFLAG > "run_$1_gasi.log"; then
        echo "   xgasi FAILED for case $1; tail of run_$1_gasi.log:"
        tail -20 "run_$1_gasi.log"
        return 1
    fi
    # only the seismograms: mesh.h5/database.h5 are partition-local by design
    # and gravity_field_*.h5 is an input to the run, not a result of it
    mkdir -p "out_$1"
    rm -f "out_$1"/*.h5
    cp OUTPUT_FILES/seismograms_*.h5 "out_$1/"
}

