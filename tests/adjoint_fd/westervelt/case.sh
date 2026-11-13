# Westervelt (xwestervelt), lossless nonlinear water box. beta = 3.5, tapered to 0 around the
# source (make_model.py); the source factor puts the peak 2 beta p / kappa0 at ~0.1
# near 10 m from the source, between source and receivers. ln(rho), ln(kappa0) and
# beta (additive, fd_tools.py) against central differences. A nonlinear adjoint needs
# save_state checkpointing (subsample is refused, see docs/adjoint.md).
SOLVER=xwestervelt
SEIS="wv:semp"
MAX_LAG=2.0
CFG_SET=("materials.domain [{tag: 0, fileorstr: tomo_files/fluid.xyz, type: tomo}]")
TRUE_PERT="fluid:kappa:0.05:-5:5:-45:15"
FD_PARAMS="fluid:rho fluid:kappa fluid:beta:0.2"
BUMP_fluid="8 0 -50 12"
case_setup() {
    mkdir -p DATA/tomo_files
    python3 "$HERE/westervelt/make_model.py" DATA/tomo_files/fluid.xyz ${BETA_ARGS:-}
}
