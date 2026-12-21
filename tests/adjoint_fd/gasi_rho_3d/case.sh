# GASI (xgasi) density kernels in a 3-D model without rotation, on the gasi case's globe:
# a 20% density anomaly, 1200 km wide, sits on one side of the mantle, so grad p0 is not
# rho g in the solid, the pressure varies over the core-mantle boundary, and the core's
# one pressure offset (Elasto_Gravity.pdf Eqs. 85-90) is not fixed by symmetry. Every
# spherical case misses these terms. The outer core is uniform, which keeps it
# hydrostatic (Eq. 83).
#   REFERENCE_FIELDS=total   the reference field follows the density (default)
#   REFERENCE_FIELDS=frozen  the kernels at fixed reference fields
REFERENCE_FIELDS=${REFERENCE_FIELDS:-total}
SOLVER=xgasi
SEIS="el:semd ac:semp"
MAX_LAG=2.0
TRUE_PERT="solid:mu:0.05:3700:250:0:250 fluid:kappa:0.05:3250:150:0:200"
FD_PARAMS="solid:rho fluid:rho"
BUMP_solid="3800 250 50 180"
BUMP_fluid="3250 200 0 150"
CFG_SET=("adjoint.reference_fields $REFERENCE_FIELDS")

case_setup() {
    python3 "$ROOT/tools/wsem/global_mesh_cube.py" --out MESH --radius 6371 \
        --core-half-size 566.958 --lateral-elements 6 --cube-material 1 \
        --layers 1221.5:1:2 3480:0:6 6371:1:10 \
        --inf-inner-radius 12742 --inf-outer-factor 2 --vacuum-elements 4 > LOG/mesh_gen.log
}

after_database() {
    # the 3-D anomaly is part of the starting model
    $TOOLS perturb --db OUTPUT_FILES/database.h5 --mesh OUTPUT_FILES/mesh.h5 \
        --group solid --param rho --eps=0.2 --center 4300 1500 500 --radius 1200
    stage grav0 mpirun -np $NP $BIN/xfwd_grav0
}

after_model_change() {
    [ $REFERENCE_FIELDS = total ] || return 0
    stage grav0_model mpirun -np $NP $BIN/xfwd_grav0
}
