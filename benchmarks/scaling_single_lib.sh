#!/bin/bash
# Harness for the single-physics scaling studies (scaling_el, scaling_ac), the
# companions of scaling_asi. Sourced through scaling_el/lib.sh or
# scaling_ac/lib.sh, which set PHYSICS=el or ac.
#
# Same box, element count and CFL as scaling_asi (its lib.sh), so the cost per
# element-step compares directly: a 120 x 120 x 67.5 km box, NE elements per
# horizontal edge and round(13 NE/32) + round(5 NE/32) layers (about 0.56 NE^3
# elements), no absorbing layer, dt = 0.75 x the mesher's recommended step.
# The difference: one material everywhere, the ASI solid (rho 2.6, vp 4.85,
# vs 2.8) for el and the ASI water (rho 1.03, vp 1.5) for ac.
#
#   el: xfwd_el, vertical force at (0, 0, -30 km)
#   ac: xfwd_ac, pressure source at (0, 0, -30 km)
#
#   run_case <name> <NE> <NP> <nstep>
#       mesh, database and the timed solver run, all inside $CASES_DIR/<name>/
#
# CASES_DIR (default <study dir>/cases), CPU_BIN (default <repo>/bin), CPU_MAP
# (default --bind-to core) and SOLVER_WRAP (put in front of the solver only, e.g.
# a profiler) can be set by the caller.

BENCH_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$BENCH_DIR/.." && pwd)"
CPU_BIN="${CPU_BIN:-$ROOT/bin}"
CPU_MAP="${CPU_MAP:---bind-to core}"
SOLVER_WRAP="${SOLVER_WRAP:-}"
: "${PHYSICS:?set PHYSICS=el or ac}"
case "$PHYSICS" in
    el) SOLVER=xfwd_el; EXAMPLE="$ROOT/EXAMPLES/solid_model"; MAT_TYPE=1
        MAT_STR="1 0 2.6 4.85 2.8" ;;
    ac) SOLVER=xfwd_ac; EXAMPLE="$ROOT/EXAMPLES/fluid_model"; MAT_TYPE=0
        MAT_STR="0 0 1.03 1.5" ;;
    *) echo "PHYSICS must be el or ac" >&2; return 1 ;;
esac
STUDY_DIR="$BENCH_DIR/scaling_$PHYSICS"
CASES_DIR="${CASES_DIR:-$STUDY_DIR/cases}"

gen_data() {   # $1 = NE: DATA/ for this resolution
    local ne=$1 nz
    nz=$(python3 -c "ne = $1; print(round(13 * ne / 32) + round(5 * ne / 32))")
    cp "$ROOT/EXAMPLES/coupling_ac_el/DATA/mesh_files/interface_top.dat" DATA/mesh_files/flat_top.dat
    cp "$ROOT/EXAMPLES/coupling_ac_el/DATA/receivers.in" DATA/receivers.in
cat > DATA/mesh.yaml <<YAML
external: false
grid:
  scaling_length: 1.0
  bounds: {x_min: -60.0, x_max: 60.0, y_min: -60.0, y_max: 60.0, z_min: -67.5}
  elements: {nx: $ne, ny: $ne}
layers:
  enable_doubling: false
  list:
    - {interface_file: "./DATA/mesh_files/flat_top.dat", nz: $nz}
materials:
  - type: $MAT_TYPE
domain:
  - material_tag: 0
    index_range: {x: [0, $((ne - 1))], y: [0, $((ne - 1))], z: [0, $((nz - 1))]}
boundaries:
  abc_type: "None"
  abs_thickness: {x: [0, 0], y: [0, 0], z: [0, 0]}
physical_groups:
  discontinuity:
    enabled: false
    location: {x: [4, 4], y: [4, 4], z: [4, 4]}
    extrapolation: false
  prescribed_free_surface:
    enabled: false
YAML
    # source at 30 km depth, 0.25 Hz gaussian as in coupling_ac_el
    if [ "$PHYSICS" = el ]; then
        printf '1\n0. 0.0 -30\n0.25\n0.0\n1.0e5\n1\n0.0 0.0 1.0\n1\n' > DATA/source.in
    else
        printf '1\n0. 0.0 -30\n0.25\n0.0\n1.0e5\n0\n1.\n1\n' > DATA/source.in
    fi
    # one uniform material, no snapshots
    sed -i -E -e "s|^(\s*fileorstr:\s*)\"[^\"]*\"|\1\"$MAT_STR\"|" \
              -e "s/^(\s*enabled:\s*)true(\s*# Legacy: SAVE_SNAPSHOT)/\1false\2/" DATA/config.yaml
}

# PML_T > 0: a PML this many elements thick on the sides and the bottom (free
# surface on top) instead of no absorbing layer. Used by partition_weights/.
apply_pml() {
    [ "${PML_T:-0}" -gt 0 ] || return 0
    sed -i -E -e 's/abc_type: "None"/abc_type: "PML"/' \
        -e "s/abs_thickness: \{x: \[0, 0\], y: \[0, 0\], z: \[0, 0\]\}/abs_thickness: {x: [$PML_T, $PML_T], y: [$PML_T, $PML_T], z: [$PML_T, 0]}/" DATA/mesh.yaml
}

# CURV=1 (a WSEM_USE_CURVSYS=ON build): the curvilinear workflow of docs/mesh.md.
# After the database, xcube2sph bends the box onto a chunk of the sphere (radius
# and centre from the cube2sph block of config.yaml: R = 6371 km at lat 0, lon 0,
# so the 120 km box spans ~1.08 degrees), then the source and receivers, given as
# (lon, lat, depth) at the positions of the Cartesian case, go through xtrans_src_rec.
curv_stage() {   # $1 = el|ac|asi, rest = mpirun command prefix
    [ "${CURV:-0}" = 1 ] || return 0
    local phys=$1; shift
    stage c2s "$@" "$CPU_BIN/xcube2sph" || return 1
    if [ "$phys" = ac ]; then
        printf '1\n0. 0. 30\n0.25\n0.0\n1.0e5\n0\n1.\n1\n' > DATA/source.in
    else
        printf '1\n0. 0. 30\n0.25\n0.0\n1.0e5\n1\n0.0 0.0 1.0\n1\n' > DATA/source.in
    fi
    # 21.3 km from the centre = 0.19155 degrees on R = 6371 km; 10.5 and 9.5 km deep
    printf '2\nTA A43 0.19155 0 10.5\nTA A43P 0.19155 0 9.5\n' > DATA/receivers.in
    stage srcrec "$CPU_BIN/xtrans_src_rec" || return 1
}

set_config() {   # $1 = dt, $2 = nstep
    sed -i -E -e "s/^(\s*dt:\s*)[0-9.eE+-]+/\1$1/" -e "s/^(\s*nstep:\s*)[0-9]+/\1$2/" \
              -e "s/^(\s*stability_check_interval:\s*)[0-9]+/\11000000/" \
              -e "s/^(\s*print_source_time_func:\s*)true/\1false/" DATA/config.yaml
}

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

run_case() {   # $1 = name, $2 = NE, $3 = NP, $4 = nstep
    local name=$1 ne=$2 np=$3 nstep=$4
    local dir="$CASES_DIR/$name"
    local mpi=(mpirun -np "$np" $CPU_MAP)
    rm -rf "$dir"; mkdir -p "$dir/OUTPUT_FILES"; cd "$dir" || return 1
    cp -r "$EXAMPLE/DATA" .
    gen_data "$ne"
    apply_pml
    echo "name=$name ne=$ne np=$np backend=cpu nstep=$nstep log=run_solve.log pml=${PML_T:-0} curv=${CURV:-0}" > case.txt
    echo "mpi=${mpi[*]}" > mpi.txt

    set_config 0.05 "$nstep"
    stage mesh "${mpi[@]}" "$CPU_BIN/xmesh3D" || return 1
    stage db   "${mpi[@]}" "$CPU_BIN/xgen_database" || return 1
    curv_stage $PHYSICS "${mpi[@]}" || return 1
    local dt
    dt=$(python3 -c "
import re; m = re.search(r'Recommended Time Step (\S+)', open('run_db.log').read())
print(f'{float(m.group(1)) * 0.05 / 0.0667548:.6g}')") || return 1
    set_config "$dt" "$nstep"
    stage solve "${mpi[@]}" $SOLVER_WRAP "$CPU_BIN/$SOLVER" || return 1

    grep -q "time elapsed" run_solve.log || return 1
    mkdir -p out; cp OUTPUT_FILES/seismograms_*.h5 out/ 2>/dev/null
    rm -rf OUTPUT_FILES
    echo "   $name: ne=$ne np=$np $PHYSICS dt=$dt $(grep 'no. elemnts in total' run_solve.log | tail -1)  $(grep 'time elapsed' run_solve.log)"
    cd "$STUDY_DIR"
}
