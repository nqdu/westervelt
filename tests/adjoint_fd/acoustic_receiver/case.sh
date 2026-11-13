# the acoustic case with the bump on pressure receiver P01: the kappa kernel there
# needs the adjoint source to vanish at the end of the record (misfit.py tapers it)
DATA_FROM=acoustic
SOLVER=xfwd_ac
SEIS="ac:semp"
MAX_LAG=2.0
TRUE_PERT="fluid:kappa:0.05:-5:5:-45:15"
FD_PARAMS="fluid:kappa fluid:rho"
BUMP_fluid="21.3 0 -29.76 6"
