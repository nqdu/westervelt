# GASI (xgasi): solid kappa/mu and fluid kappa kernels, Elasto_Gravity.pdf Eq. (131)
# at fixed density. The regression_gasi globe (external MESH built here), source
# just above the CMB, one fluid (pressure) and one solid receiver. Rotation is
# exaggerated in the dynamics only: the reference field is computed without it
# and its OMEGA attribute set to the config's afterwards, so g stays the
# non-rotating one. Needs a CPU build (the adjoint with gravity is CPU only).
SOLVER=xgasi
SEIS="el:semd ac:semp"
MAX_LAG=2.0
TRUE_PERT="solid:mu:0.05:3700:250:0:250 fluid:kappa:0.05:3250:150:0:200"
FD_PARAMS="solid:kappa solid:mu fluid:kappa"
BUMP_solid="3800 250 50 180"
BUMP_fluid="3250 200 0 150"

case_setup() {
    python3 "$ROOT/tools/wsem/global_mesh_cube.py" --out MESH --radius 6371 \
        --core-half-size 566.958 --lateral-elements 6 --cube-material 1 \
        --layers 1221.5:1:2 3480:0:6 6371:1:10 \
        --inf-inner-radius 12742 --inf-outer-factor 2 --vacuum-elements 4 > LOG/mesh_gen.log
}

after_database() {
    # reference field without rotation, then the dynamics' OMEGA copied in from a
    # second reference run with it (the attribute is in the solver's units)
    local cfg=DATA/config.yaml rot
    rot=$(python3 -c "import yaml;print(', '.join(str(x) for x in yaml.safe_load(open('$cfg'))['simulation']['rotation']))")
    $TOOLS setcfg $cfg simulation.rotation "[$rot]"
    $TOOLS setcfg $cfg gravity.reference_file gravity_field_rot
    stage grav0_rot mpirun -np $NP $BIN/xfwd_grav0
    $TOOLS setcfg $cfg simulation.rotation "[0.0, 0.0, 0.0]"
    $TOOLS setcfg $cfg gravity.reference_file gravity_field_gasi
    stage grav0 mpirun -np $NP $BIN/xfwd_grav0
    $TOOLS setcfg $cfg simulation.rotation "[$rot]"
    python3 - <<PY
import h5py
with h5py.File('OUTPUT_FILES/gravity_field_rot.h5', 'r') as f:
    om = f.attrs['OMEGA'][:]
with h5py.File('OUTPUT_FILES/gravity_field_gasi.h5', 'a') as f:
    f.attrs['OMEGA'] = om
print('reference OMEGA set to', om)
PY
}
