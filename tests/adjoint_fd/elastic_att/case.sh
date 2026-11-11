# the elastic half space with attenuation, xfwd_el: kappa/mu with the memory
# variables, and the Q^-1 kernels (additive perturbation, rebuilt factors)
DATA_FROM=elastic
SOLVER=xfwd_el
SEIS="el:semd"
MAX_LAG=1.0
CFG_SET=("materials.domain [{tag: 0, fileorstr: '1 1 3.3 8.0 4.62 150 60', type: str}]")
CHECK_SLS=1
TRUE_PERT="solid:mu:0.06:3:3:-4:5"
FD_PARAMS="solid:kappa solid:mu solid:Qmu:0.003 solid:Qkappa:0.003"
BUMP_solid="5 2 -6 4"
