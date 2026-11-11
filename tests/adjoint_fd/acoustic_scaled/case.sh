# the water box run in scaled units: the pressure adjoint source (a second time
# derivative) is converted on reading and the kernels on writing, which unit scaling
# factors would not exercise
DATA_FROM=acoustic
SOLVER=xfwd_ac
SEIS="ac:semp"
MAX_LAG=2.0
CFG_SET=("scaling.density 2.0" "scaling.modulus 30.0" "scaling.force 1000.0")
MESH_SET=("grid.scaling_length 5.0")
TRUE_PERT="fluid:kappa:0.05:-5:5:-45:15"
FD_PARAMS="fluid:rho fluid:kappa"
BUMP_fluid="8 0 -50 12"
