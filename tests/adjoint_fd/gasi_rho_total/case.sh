# GASI density kernels with the reference fields' change (adjoint.reference_fields:
# total, Elasto_Gravity.pdf Eq. 131 with delta g, delta H, delta p0 through the
# reference stage): the gasi_rho case, with the reference field recomputed for
# every model run (after_model_change), so the central difference sees it too.
source "$HERE/gasi/case.sh"
DATA_FROM=gasi
FD_PARAMS="solid:rho fluid:rho"
CFG_SET=("adjoint.reference_fields total")

after_model_change() {
    # the non-rotating reference field of the current database, with the
    # dynamics' OMEGA (saved by after_database) set into it
    local cfg=DATA/config.yaml rot
    rot=$(python3 -c "import yaml;print(', '.join(str(x) for x in yaml.safe_load(open('$cfg'))['simulation']['rotation']))")
    $TOOLS setcfg $cfg simulation.rotation "[0.0, 0.0, 0.0]"
    mpirun -np $NP $BIN/xfwd_grav0 > LOG/grav0_model.log 2>&1 || { tail -20 LOG/grav0_model.log; exit 1; }
    $TOOLS setcfg $cfg simulation.rotation "[$rot]"
    python3 - <<PY
import h5py
with h5py.File('OUTPUT_FILES/gravity_field_rot.h5', 'r') as f:
    om = f.attrs['OMEGA'][:]
with h5py.File('OUTPUT_FILES/gravity_field_gasi.h5', 'a') as f:
    f.attrs['OMEGA'] = om
PY
}
