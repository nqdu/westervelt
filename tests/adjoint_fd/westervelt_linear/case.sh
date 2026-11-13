# the westervelt box with beta = 0 everywhere (a linear fluid): the beta kernel at
# beta = 0, and the save mode subsample, which only a linear Westervelt adjoint
# accepts (run it with SAVE_STATE=subsample)
DATA_FROM=westervelt
BETA_ARGS="--beta 0"
source "$HERE/westervelt/case.sh"
FD_PARAMS="fluid:rho fluid:kappa"   # no beta dataset in a linear database
