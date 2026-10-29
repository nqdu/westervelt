#!/bin/bash
# Shared harness for the GASI scaling study. Sourced by the slurm scripts.
#
# The physical case is the one of benchmarks/regression_gasi (central-cube PREM
# globe, fluid outer core, vacuum buffer + infinite elements, gravity ON, no
# rotation); only the resolution, the rank count and the backend change.
#
#   make_mesh <NE>
#       external hex mesh with NE lateral elements per chunk edge, refined
#       isotropically from the regression mesh (NE=6, radial 2/6/10 + 4 vacuum).
#       Written once to meshes/ne<NE>/ and shared by every case that uses it.
#
#   run_case <name> <NE> <NP> <cpu|gpu|gpufix> <nstep>
#       mesh partition, database, reference field and the timed xgasi run, all
#       inside cases/<name>/. Every case owns its directory: the mesh, the
#       database and the reference field are partition-dependent, and a shared
#       OUTPUT_FILES is how two runs silently corrupt each other.
#
# Nothing here pipes a solver into another command: under `set -e` a pipeline
# reports the LAST command's status and a crashed solver would go unnoticed.

SCAL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCAL_DIR/../.." && pwd)"
CPU_BIN="${CPU_BIN:-$ROOT/bin}"
GPU_BIN="${GPU_BIN:-$ROOT/build_gpu/bin}"
# "gpufix" labels the GPU runs made after the two-stage dot product went into
# src/kernels/gpu/spmat_blas.cu and build_gpu/ was rebuilt (2026-10-11). The
# "gpu" cases already on disk were run with the 2026-10-06 build of the same
# directory, i.e. before it; re-running backend "gpu" now would give "gpufix".
GPUFIX_BIN="${GPUFIX_BIN:-$ROOT/build_gpu/bin}"

# radial element counts of the regression mesh at NE=6:
# inner core, outer core, mantle, vacuum buffer
radial_counts() {   # $1 = NE
    python3 -c "
ne = $1
print(*[max(1, round(ne / 6 * n)) for n in (2, 6, 10, 4)])"
}

make_mesh() {   # $1 = NE
    local ne=$1 dir="$SCAL_DIR/meshes/ne$1"
    [ -f "$dir/.done" ] && return 0
    mkdir -p "$dir"
    local nz; read -r -a nz <<< "$(radial_counts "$ne")"
    local t0=$SECONDS
    python3 "$ROOT/tools/wsem/global_mesh_cube.py" --out "$dir" --radius 6371 \
        --core-half-size 566.958 --lateral-elements "$ne" --cube-material 1 \
        --layers "1221.5:1:${nz[0]}" "3480:0:${nz[1]}" "6371:1:${nz[2]}" \
        --inf-inner-radius 12742 --inf-outer-factor 2 \
        --vacuum-elements "${nz[3]}" > "$dir/mesher.log"
    echo "$((SECONDS - t0))" > "$dir/.done"
    echo "   mesh ne=$ne (radial ${nz[*]}) generated in $((SECONDS - t0)) s"
}

gen_config() {   # $1 = dt, $2 = nstep
cat > DATA/config.yaml <<YAML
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
  reference_file: "gravity_field_gasi"
source: {format: "ascii", filename: "source.in", use_external_stf: false, stf_file: "stf.h5"}
receivers: {format: "ascii", filename: "receivers.in"}
simulation:
  dt: $1
  nstep: $2
  rotation: [0.0, 0.0, 0.0]
  time_scheme: "Newmark"
  # larger than nstep: the solver then reports only at step 5 and at the end,
  # which is exactly the pair collect.py needs to drop the warm-up steps
  stability_check_interval: 1000000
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

# run one stage, keep its log, record its wall time, and stop on failure
stage() {   # $1 = stage name, rest = command
    local name=$1; shift
    local t0=$SECONDS
    if ! "$@" > "run_${name}.log" 2>&1; then
        echo "   $name FAILED in $(pwd); tail of run_${name}.log:"
        tail -20 "run_${name}.log"
        return 1
    fi
    echo "$name $((SECONDS - t0))" >> stages.txt
}

run_case() {   # $1 = name, $2 = NE, $3 = NP, $4 = cpu|gpu, $5 = nstep
    local name=$1 ne=$2 np=$3 backend=$4 nstep=$5
    local dir="$SCAL_DIR/cases/$name"
    local bin gpuflag mpi
    if [ "$backend" = "gpu" ] || [ "$backend" = "gpufix" ]; then
        # one rank per GPU: the solver picks device rank % device_count, and
        # ppr:4:node keeps that a bijection on every node of the allocation
        bin="$GPU_BIN"; gpuflag="--gpu_mode"
        [ "$backend" = "gpufix" ] && bin="$GPUFIX_BIN"
        mpi=(mpirun -np "$np" --map-by ppr:4:node:PE=4)
    else
        bin="$CPU_BIN"; gpuflag=""
        mpi=(mpirun -np "$np" --bind-to core)
    fi

    make_mesh "$ne" || return 1
    rm -rf "$dir"
    mkdir -p "$dir/DATA" "$dir/OUTPUT_FILES"
    cd "$dir"
    ln -s "$SCAL_DIR/meshes/ne$ne" MESH
    cp "$ROOT/benchmarks/regression_prem_cube/DATA/prem.dat" DATA/
    cp "$ROOT/benchmarks/regression_prem_cube/DATA/mesh.yaml" DATA/
    # source and receivers of regression_gasi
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
XX R1 5200.0 0.0 0.0
XX R2 5000.0 200.0 0.0
EOF
    echo "name=$name ne=$ne np=$np backend=$backend nstep=$nstep" > case.txt

    # the time step is not known until the database reports it; any value does
    # for the two meshing stages, which do not read it
    gen_config 0.5 "$nstep"
    stage mesh "${mpi[@]}" "$bin/xmesh3D" || return 1
    stage db   "${mpi[@]}" "$bin/xgen_database" || return 1

    # regression_gasi runs dt = 0.5 where the mesher recommends 0.7546 at
    # CFL 0.5; keep that ratio so every resolution sits at the same CFL
    local dt
    dt=$(python3 - <<'EOF'
import re
m = re.search(r"Recommended Time Step (\S+)", open("run_db.log").read())
print(f"{float(m.group(1)) * 0.5 / 0.754646:.6g}")
EOF
) || return 1
    gen_config "$dt" "$nstep"

    stage grav0 "${mpi[@]}" "$bin/xfwd_grav0" $gpuflag || return 1
    rm -f OUTPUT_FILES/seismograms_*.h5
    stage gasi  "${mpi[@]}" "$bin/xgasi" $gpuflag || return 1

    ls OUTPUT_FILES/seismograms_*.h5 > /dev/null || return 1   # a run without them is not a run
    grep -q "time elapsed" run_gasi.log || return 1
    mkdir -p out
    cp OUTPUT_FILES/seismograms_*.h5 out/
    # mesh, database, reference field and the per-rank text dump of xfwd_grav0
    # are several GB on the large meshes and are never read again
    rm -rf OUTPUT_FILES

    echo "   $name: ne=$ne np=$np $backend dt=$dt  $(grep 'time elapsed' run_gasi.log)"
    cd "$SCAL_DIR"
}
