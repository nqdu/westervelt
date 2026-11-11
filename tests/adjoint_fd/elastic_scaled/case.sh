# the elastic half space run in scaled units: the adjoint sources are converted on
# reading and the kernels on writing, which unit scaling factors would not exercise
DATA_FROM=elastic
SOLVER=xfwd_el
SEIS="el:semd"
MAX_LAG=1.0
CFG_SET=("scaling.density 2.0" "scaling.modulus 30.0" "scaling.force 1000.0")
MESH_SET=("grid.scaling_length 5.0")
TRUE_PERT="solid:mu:0.06:3:3:-4:5"
FD_PARAMS="solid:rho solid:kappa solid:mu"
BUMP_solid="5 2 -6 4"
