#!/bin/bash
# Harness for the ASI (acoustic-elastic, no gravity) scaling study. Sourced by
# the slurm scripts.
#
# The physical case is EXAMPLES/coupling_ac_el: a 120 x 120 km box, solid
# (z in [-67.5, -18.75] km) under a water layer (z in [-18.75, 0]), a vertical
# force at 30 km depth, free surface on top. It is refined isotropically:
#
#   NE elements per horizontal edge, round(13 NE/32) solid and round(5 NE/32)
#   water layers  ->  about 0.56 NE^3 elements
#
# One difference from the example: no absorbing layer (abc_type None). A PML of
# fixed thickness in elements covers a different fraction of every mesh and
# costs more per element, which would add a load-balance effect to the curves.
#
# The time loop is explicit with no global solve, so the step time measures
# the element kernels and the MPI halo exchange -- the parallelization itself.
#
#   run_case <name> <NE> <NP> <cpu|gpu|gpuaware> <nstep>
#       mesh, database and the timed xasi run, all inside $CASES_DIR/<name>/

SCAL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCAL_DIR/../.." && pwd)"
CPU_BIN="${CPU_BIN:-$ROOT/bin}"
GPU_BIN="${GPU_BIN:-$ROOT/build_gpu/bin}"
# backend "gpuaware": built with -DWSEM_ENABLE_GPU_AWARE=ON, so the halo exchange
# hands device buffers straight to MPI instead of staging them through host
# memory ("gpu" = build_gpu, staged)
GPUAWARE_BIN="${GPUAWARE_BIN:-$ROOT/build_gpu_aware/bin}"
EXAMPLE="$ROOT/EXAMPLES/coupling_ac_el"
# where the cases go (a machine-specific study sets its own, e.g. trillium_cpu/cases)
CASES_DIR="${CASES_DIR:-$SCAL_DIR/cases}"
# CPU rank placement; override per case for runs spread over several nodes,
# e.g. CPU_MAP="--map-by ppr:48:node --bind-to core"
CPU_MAP="${CPU_MAP:---bind-to core}"
# optional command put in front of xasi on every rank (e.g. a profiler wrapper);
# the meshing stages never get it
ASI_WRAP="${ASI_WRAP:-}"
# optional LD_PRELOAD for the timed xasi stage only (never the mesher or the
# database), e.g. rorqual/tools/libmpi_timer.so, which writes mpi_prof.txt
ASI_PRELOAD="${ASI_PRELOAD:-}"
# which solver (default asi, the study of this directory). The pure-physics
# studies in ../scaling_el and ../scaling_ac reuse this harness on the same box
# and element count with one material everywhere:
#   asi  solid under water (tags 1 / 0), xasi, the force source at 30 km
#   el   solid in both layers, xfwd_el, the same force source
#   ac   water in both layers, xfwd_ac, a pressure source at the same point
# A pure run lists ONE material, as tag 0, in mesh.yaml and config.yaml: the
# mesher keeps every listed material and xgen_database aborts on one that no
# element carries.
PHYSICS="${PHYSICS:-asi}"
case "$PHYSICS" in
    asi) TAG_LOW=1; TAG_TOP=0; MAT_TYPES="0 1"; SOLVER=xasi;    STAGE=asi ;;
    el)  TAG_LOW=0; TAG_TOP=0; MAT_TYPES="1";   SOLVER=xfwd_el; STAGE=fwd ;;
    ac)  TAG_LOW=0; TAG_TOP=0; MAT_TYPES="0";   SOLVER=xfwd_ac; STAGE=fwd ;;
    *)   echo "lib.sh: PHYSICS=$PHYSICS is not asi, el or ac" >&2; return 1 ;;
esac

layers() {   # $1 = NE -> "nz_solid nz_fluid"
    python3 -c "ne = $1; print(round(13 * ne / 32), round(5 * ne / 32))"
}

gen_mesh_yaml() {   # $1 = NE
    local ne=$1 nzs nzf
    read -r nzs nzf <<< "$(layers "$ne")"
cat > DATA/mesh.yaml <<YAML
external: false
grid:
  scaling_length: 1.0
  bounds: {x_min: -60.0, x_max: 60.0, y_min: -60.0, y_max: 60.0, z_min: -67.5}
  elements: {nx: $ne, ny: $ne}
layers:
  enable_doubling: false
  list:
    - {interface_file: "./DATA/mesh_files/interface_ocean_bottom.dat", nz: $nzs}
    - {interface_file: "./DATA/mesh_files/interface_top.dat", nz: $nzf}
materials:
$(for t in $MAT_TYPES; do echo "  - type: $t"; done)
domain:
  - material_tag: $TAG_LOW
    index_range: {x: [0, $((ne - 1))], y: [0, $((ne - 1))], z: [0, $((nzs - 1))]}
  - material_tag: $TAG_TOP
    index_range: {x: [0, $((ne - 1))], y: [0, $((ne - 1))], z: [$nzs, $((nzs + nzf - 1))]}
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

# pure physics only (asi: nothing to do). config.yaml lists the water (tag 0)
# and the solid (tag 1); keep the one material of the mesh, as tag 0. For
# acoustic, the example's vertical force becomes a pressure source of unit
# amplitude at the same point (format of EXAMPLES/fluid_model/DATA/source.in).
set_physics_inputs() {
    [ "$PHYSICS" = asi ] && return 0
    if [ "$PHYSICS" = el ]; then
        sed -i -E -e '/^    - tag: 0$/,+2d' -e 's/^    - tag: 1$/    - tag: 0/' DATA/config.yaml
        grep -q 'tomo_1layer_water' DATA/config.yaml && { echo "set_physics_inputs: water still in config.yaml"; return 1; }
        return 0
    fi
    sed -i -E '/^    - tag: 1$/,+2d' DATA/config.yaml
    grep -q 'tomo_1layer_bench' DATA/config.yaml && { echo "set_physics_inputs: solid still in config.yaml"; return 1; }
    sed -i -E -e 's/^1(\s+# sourcetype)/0\1/' \
              -e 's/^0\.0 0\.0 1\.0(\s+# fx,fy,fz)/1.\1 -> pressure amplitude/' DATA/source.in
    grep -qE '^0\s+# sourcetype' DATA/source.in || { echo "set_physics_inputs: sourcetype not changed"; return 1; }
}

set_config() {   # $1 = dt, $2 = nstep: the example's config with these two changed
    sed -i -E -e "s/^(\s*dt:\s*)[0-9.eE+-]+/\1$1/" -e "s/^(\s*nstep:\s*)[0-9]+/\1$2/" \
              -e "s/^(\s*stability_check_interval:\s*)[0-9]+/\11000000/" \
              -e "s/^(\s*print_source_time_func:\s*)true/\1false/" DATA/config.yaml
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
    local dir="$CASES_DIR/$name" bin gpuflag mpi
    if [ "$backend" = "gpu" ] || [ "$backend" = "gpuaware" ]; then
        # one rank per GPU: the solver picks device rank % device_count
        bin="$GPU_BIN"; gpuflag="--gpu_mode"
        [ "$backend" = "gpuaware" ] && bin="$GPUAWARE_BIN"
        mpi=(mpirun -np "$np" --map-by ppr:4:node:PE=4)
    else
        bin="$CPU_BIN"; gpuflag=""
        mpi=(mpirun -np "$np" $CPU_MAP)
    fi
    rm -rf "$dir"; mkdir -p "$dir/OUTPUT_FILES"; cd "$dir" || return 1
    cp -r "$EXAMPLE/DATA" .
    gen_mesh_yaml "$ne"
    apply_pml
    set_physics_inputs || return 1
    echo "name=$name ne=$ne np=$np backend=$backend nstep=$nstep physics=$PHYSICS pml=${PML_T:-0} curv=${CURV:-0}" > case.txt
    echo "mpi=${mpi[*]}" > mpi.txt

    set_config 0.05 "$nstep"   # dt is not read by the two meshing stages
    if [ -n "${REUSE_DB:-}" ]; then
        # the mesh and database of another case with the same NE, NP and physics
        # (the staged GPU run, for the CUDA-aware one): copied, not linked, as
        # the solver may open them read-write. Its stage times are kept.
        local f
        for f in "$REUSE_DB"/OUTPUT_FILES/*; do
            case "$(basename "$f")" in seismograms_*) ;; *) cp "$f" OUTPUT_FILES/ || return 1 ;; esac
        done
        cp "$REUSE_DB"/run_mesh.log "$REUSE_DB"/run_db.log . || return 1
        grep -E '^(mesh|db) ' "$REUSE_DB/stages.txt" > stages.txt
        echo "reused_db=$(basename "$REUSE_DB")" >> case.txt
    else
        stage mesh "${mpi[@]}" "$bin/xmesh3D" || return 1
        stage db   "${mpi[@]}" "$bin/xgen_database" || return 1
    fi
    [ -n "${REUSE_DB:-}" ] || curv_stage $PHYSICS "${mpi[@]}" || return 1
    # the example runs at dt = 0.05 where the mesher recommends 0.0668 (CFL 0.5);
    # keep that ratio so every resolution sits at the same CFL
    local dt
    dt=$(python3 -c "
import re; m = re.search(r'Recommended Time Step (\S+)', open('run_db.log').read())
print(f'{float(m.group(1)) * 0.05 / 0.0667548:.6g}')") || return 1
    set_config "$dt" "$nstep"
    rm -f OUTPUT_FILES/seismograms_*.h5
    local pre=()
    [ -n "$ASI_PRELOAD" ] && pre=(-x LD_PRELOAD="$ASI_PRELOAD")
    [ -n "${MPI_TIMER_TRACE:-}" ] && pre+=(-x MPI_TIMER_TRACE)
    stage $STAGE "${mpi[@]}" "${pre[@]}" $ASI_WRAP "$bin/$SOLVER" $gpuflag || return 1

    ls OUTPUT_FILES/seismograms_*.h5 > /dev/null || return 1
    grep -q "time elapsed" run_$STAGE.log || return 1
    mkdir -p out; cp OUTPUT_FILES/seismograms_*.h5 out/
    # the databases are large and never read again, unless KEEP_DB asks for them
    if [ -z "${KEEP_DB:-}" ]; then rm -rf OUTPUT_FILES; fi
    echo "   $name: ne=$ne np=$np $backend dt=$dt $(grep 'no. elemnts in total' run_$STAGE.log | tail -1)  $(grep 'time elapsed' run_$STAGE.log)"
    cd "$SCAL_DIR"
}
