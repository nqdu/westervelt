# elastic half space, xfwd_el
SOLVER=xfwd_el
SEIS="el:semd"                      # <file suffix>:<measure> per seismogram file
MAX_LAG=1.0                         # cc search range, seconds
TRUE_PERT="solid:mu:0.06:3:3:-4:5"  # group:param:dlnm:cx:cy:cz:radius of the "observed" model
FD_PARAMS="solid:rho solid:kappa solid:mu"
BUMP_solid="5 2 -6 4"               # cx cy cz radius of the test perturbation
