#!/bin/bash
# Shared by slurm_compare.sh and slurm_scan.sh: one mesh, several timed solver runs
# on it. The case (box, materials, source, curvilinear workflow) is the one of
# ../scaling_asi/lib.sh.
#
#   prepare <name> <el|ac|asi> <cart|curv> <pml thickness> <bin dir> ['partition: {...}'] [material]
#       DATA/, mesh and database in $CASES/<name>, made with <bin dir>
#       material: iso (default), visco, aniso or anisovisco, see set_material
#   solve <name> <label> <rep> <bin dir>
#       one timed solver run in $CASES/<name>, log run_<label>_<rep>.log
#   finish <name>
#       delete the mesh and database, keep the logs and seismograms
#
# NE, NP, NSTEP: elements per edge (about 0.56 NE^3 in all), ranks, steps.
# If libmpi_timer.so (from ../scaling_asi/rorqual/tools/mpi_timer.c) lies in this
# folder, every timed run loads it for the split into compute and MPI.
CMP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NE=${NE:-151}; NP=${NP:-192}; NSTEP=${NSTEP:-300}
CASES="${CASES:-$CMP_DIR/cases}"
MAP="${MAP:---bind-to core}"
MPI_TIMER="$CMP_DIR/libmpi_timer.so"; [ -f "$MPI_TIMER" ] || MPI_TIMER=""

# the same water and rock as property strings, with attenuation (visco: 5 mechanisms,
# fitted automatically) and/or the rock given by its 21 moduli (aniso)
set_material() {   # $1 = iso|visco|aniso|anisovisco
    [ "$1" = iso ] && return 0
    python3 - "$1" <<'PY'
import re, sys
kind = sys.argv[1]
if kind not in ("visco", "aniso", "anisovisco"):
    sys.exit(f"set_material: unknown material {kind}")
att, aniso = "visco" in kind, "aniso" in kind
rho, vp, vs = 2.6, 4.85, 2.8
mu = rho * vs**2; c11 = rho * vp**2; lam = c11 - 2 * mu
c = [(c11 if i == j else lam) if j < 3 else (mu if i == j else 0) for i in range(6) for j in range(i, 6)]
rock = f"2 {att:d} {rho} " + " ".join(f"{x:.6g}" for x in c) if aniso else f"1 {att:d} {rho} {vp} {vs}"
water = f"0 {att:d} 1.03 1.5"
if att:
    rock += " 200 100"; water += " 1000"
s = open("DATA/config.yaml").read()
n = 0
for name, text in (("water", water), ("bench", rock)):
    s, k = re.subn(rf'"\./tomo_files/tomo_1layer_{name}\.xyz"\n(\s*)type: "tomo"',
                   lambda m: f'"{text}"\n{m[1]}type: "str"', s)
    n += k
s, k = re.subn(r"user_att: true", "user_att: false", s)
if n < 1 or k != 1:
    sys.exit("set_material: config.yaml has not the expected form")
open("DATA/config.yaml", "w").write(s)
PY
}

prepare() {
    local name=$1 phys=$2 geom=$3 pml=$4 bin=$5 section=${6:-} material=${7:-iso}
    (
        export PHYSICS=$phys CPU_BIN=$bin CASES_DIR=$CASES PML_T=$pml CURV=0
        [ "$geom" = curv ] && CURV=1
        source "$CMP_DIR/../scaling_asi/lib.sh"
        rm -rf "${CASES:?}/$name"; mkdir -p "$CASES/$name/OUTPUT_FILES"; cd "$CASES/$name" || exit 1
        cp -r "$EXAMPLE/DATA" .
        gen_mesh_yaml "$NE"; apply_pml
        [ -n "$section" ] && echo "$section" >> DATA/mesh.yaml
        set_physics_inputs || exit 1
        set_material "$material" || exit 1
        set_config 0.05 "$NSTEP"
        mpi=(mpirun -np "$NP" $MAP)
        stage mesh "${mpi[@]}" "$bin/xmesh3D" || exit 1
        stage db "${mpi[@]}" "$bin/xgen_database" || exit 1
        curv_stage "$phys" "${mpi[@]}" || exit 1
        # the CFL ratio of the example, as in ../scaling_asi/lib.sh
        dt=$(python3 -c "
import re; m = re.search(r'Recommended Time Step (\S+)', open('run_db.log').read())
print(f'{float(m.group(1)) * 0.05 / 0.0667548:.6g}')") || exit 1
        set_config "$dt" "$NSTEP"
        echo "name=$name phys=$phys geom=$geom pml=$pml ne=$NE np=$NP nstep=$NSTEP material=$material solver=$SOLVER" > case.txt
        echo "$section" > partition.txt
    ) || { echo "   PREPARE FAILED: $name"; return 1; }
}

solve() {
    local name=$1 label=$2 rep=$3 bin=$4
    (
        cd "$CASES/$name" || exit 1
        solver=$(sed 's/.*solver=//' case.txt)
        rm -f OUTPUT_FILES/seismograms_*.h5 mpi_prof.txt
        pre=(); [ -n "${MPI_TIMER:-}" ] && pre=(-x "LD_PRELOAD=$MPI_TIMER")
        mpirun -np "$NP" $MAP "${pre[@]}" "$bin/$solver" ${SOLVER_ARGS:-} > "run_${label}_$rep.log" 2>&1 ||
            { tail -5 "run_${label}_$rep.log"; exit 1; }
        [ -f mpi_prof.txt ] && mv mpi_prof.txt "mpi_${label}_$rep.txt"
        mkdir -p "out_$label"; cp OUTPUT_FILES/seismograms_*.h5 "out_$label/"
        echo "   $name $label $rep $(grep 'time elapsed' "run_${label}_$rep.log")"
    ) || { echo "   SOLVE FAILED: $name $label $rep"; return 1; }
}

finish() { rm -rf "${CASES:?}/$1/OUTPUT_FILES"; }

# the environment of a Trillium CPU node
cpu_env() {
    module use $HOME/.modules; module load fwi/work
    export OMP_NUM_THREADS=1 UCX_VFS_ENABLE=n   # UCX's vfs thread can segfault at start-up
}
