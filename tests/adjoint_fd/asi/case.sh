# water layer over a solid half space, xasi
SOLVER=xasi
SEIS="el:semd ac:semp"
MAX_LAG=2.0
TRUE_PERT="solid:mu:0.06:-3:3:-18:8"
FD_PARAMS="solid:rho solid:kappa solid:mu fluid:rho fluid:kappa"
BUMP_solid="6 3 -20 6"
BUMP_fluid="5 0 -6 5"
