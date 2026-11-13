# the elastic case with the bump on receiver R01, where the adjoint field is singular
DATA_FROM=elastic
SOLVER=xfwd_el
SEIS="el:semd"
MAX_LAG=1.0
TRUE_PERT="solid:mu:0.06:3:3:-4:5"
FD_PARAMS="solid:rho solid:kappa solid:mu"
BUMP_solid="10 0 -1.5 2.5"
